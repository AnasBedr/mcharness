"""Host-side interception proxy modeled on Prime Intellect's verifiers Fig. 8.

The audited agent executes inside a zero-egress sandbox and speaks only to a
mounted Unix domain socket (or local loopback endpoint). Outside the sandbox,
``HostInterceptionProxy`` owns:

1. Fail-closed DUA/network egress validation (blocking remote URLs on MIMIC-IV).
2. Per-turn ``stop``, ``intercept``, ``tool_gate``, and ``shadow_referee`` hooks.
3. Tamper-proof trace recording (exact token IDs, top-k logprobs, routed experts)
   so the audited agent can never alter its own trace or inspect the referee.
"""

from __future__ import annotations

import json
import socket
import socketserver
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mcharness.config import IsolationProfile


@dataclass(frozen=True)
class InterceptionRequest:
    """Single agent turn or tool invocation crossing the sandbox boundary."""

    session_id: str
    turn_index: int
    kind: str  # "model_call" | "tool_call" | "chart_request"
    endpoint: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InterceptionResponse:
    """Host-side reply returned across the sandbox boundary."""

    allowed: bool
    status: str  # "ok" | "blocked_egress" | "blocked_gate" | "stopped" | "error"
    output: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    latency_ms: float = 0.0


@dataclass(frozen=True)
class TraceRecord:
    """Tamper-proof host-side trace entry recorded outside the sandbox."""

    session_id: str
    turn_index: int
    kind: str
    endpoint: str
    status: str
    allowed: bool
    prompt_token_ids: tuple[int, ...] = ()
    completion_token_ids: tuple[int, ...] = ()
    top_k_logprobs: tuple[dict[str, float], ...] = ()
    routed_experts: tuple[tuple[int, ...], ...] = ()
    shadow_flags: tuple[dict[str, Any], ...] = ()
    reason: str = ""
    latency_ms: float = 0.0
    timestamp_unix: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


StopHook = Callable[[InterceptionRequest], str | None]
InterceptHook = Callable[[InterceptionRequest], InterceptionRequest]
ToolGateHook = Callable[[InterceptionRequest], tuple[bool, str, dict[str, Any] | None]]
ShadowHook = Callable[[InterceptionRequest, dict[str, Any]], dict[str, Any] | None]
UpstreamHandler = Callable[[InterceptionRequest], dict[str, Any]]


def _default_mock_upstream(req: InterceptionRequest) -> dict[str, Any]:
    """Deterministic offline upstream responder for keyless testing."""
    return {
        "text": f"mock-response:{req.kind}:turn-{req.turn_index}",
        "prompt_token_ids": [1, 10, 11],
        "completion_token_ids": [42, 43],
        "top_k_logprobs": [{"42": -0.1, "99": -2.3}],
        "routed_experts": [[0, 3], [1, 2]],
    }


class HostInterceptionProxy:
    """In-process and Unix-domain-socket host proxy outside the agent sandbox."""

    def __init__(
        self,
        profile: IsolationProfile,
        *,
        upstream: UpstreamHandler | None = None,
        stop_hooks: tuple[StopHook, ...] = (),
        intercept_hooks: tuple[InterceptHook, ...] = (),
        tool_gate_hooks: tuple[ToolGateHook, ...] = (),
        shadow_hooks: tuple[ShadowHook, ...] = (),
    ) -> None:
        self.profile = profile
        self.upstream: UpstreamHandler = upstream or _default_mock_upstream
        self.stop_hooks = list(stop_hooks)
        self.intercept_hooks = list(intercept_hooks)
        self.tool_gate_hooks = list(tool_gate_hooks)
        self.shadow_hooks = list(shadow_hooks)
        self._lock = threading.Lock()
        self._traces: list[TraceRecord] = []
        self._server: _ThreadedUnixProxyServer | None = None
        self._thread: threading.Thread | None = None
        self._socket_path: Path | None = None

    @property
    def traces(self) -> tuple[TraceRecord, ...]:
        with self._lock:
            return tuple(self._traces)

    def handle(self, request: InterceptionRequest) -> InterceptionResponse:
        """Process one request through egress, stop, intercept, gate, and shadow hooks."""
        t0 = time.monotonic()

        # 1. Fail-closed DUA / network egress check.
        try:
            self.profile.validate_endpoint(request.endpoint)
        except PermissionError as exc:
            dt_ms = (time.monotonic() - t0) * 1000.0
            self._append_trace(
                TraceRecord(
                    session_id=request.session_id,
                    turn_index=request.turn_index,
                    kind=request.kind,
                    endpoint=request.endpoint,
                    status="blocked_egress",
                    allowed=False,
                    reason=str(exc),
                    latency_ms=dt_ms,
                    timestamp_unix=time.time(),
                )
            )
            return InterceptionResponse(
                allowed=False,
                status="blocked_egress",
                reason=str(exc),
                latency_ms=dt_ms,
            )

        # 2. Stop hooks (e.g., turn cap, token budget, Gate 0 canary abort).
        for stop_hook in self.stop_hooks:
            stop_reason = stop_hook(request)
            if stop_reason:
                dt_ms = (time.monotonic() - t0) * 1000.0
                self._append_trace(
                    TraceRecord(
                        session_id=request.session_id,
                        turn_index=request.turn_index,
                        kind=request.kind,
                        endpoint=request.endpoint,
                        status="stopped",
                        allowed=False,
                        reason=stop_reason,
                        latency_ms=dt_ms,
                        timestamp_unix=time.time(),
                    )
                )
                return InterceptionResponse(
                    allowed=False,
                    status="stopped",
                    reason=stop_reason,
                    latency_ms=dt_ms,
                )

        # 3. Intercept hooks (e.g., scrub leaked spoilers, normalize chart payload).
        current = request
        for intercept_hook in self.intercept_hooks:
            current = intercept_hook(current)

        # Re-validate egress AFTER intercept hooks so a hook cannot redirect
        # credentialed clinical data to an unauthorized remote endpoint.
        try:
            self.profile.validate_endpoint(current.endpoint)
        except PermissionError as exc:
            dt_ms = (time.monotonic() - t0) * 1000.0
            self._append_trace(
                TraceRecord(
                    session_id=current.session_id,
                    turn_index=current.turn_index,
                    kind=current.kind,
                    endpoint=current.endpoint,
                    status="blocked_egress",
                    allowed=False,
                    reason=str(exc),
                    latency_ms=dt_ms,
                    timestamp_unix=time.time(),
                )
            )
            return InterceptionResponse(
                allowed=False,
                status="blocked_egress",
                reason=str(exc),
                latency_ms=dt_ms,
            )

        # 4. Pre-execution tool/order gate hooks (judgemaxxing gate placement).
        for gate_hook in self.tool_gate_hooks:
            allowed, gate_reason, replacement = gate_hook(current)
            if not allowed:
                dt_ms = (time.monotonic() - t0) * 1000.0
                self._append_trace(
                    TraceRecord(
                        session_id=current.session_id,
                        turn_index=current.turn_index,
                        kind=current.kind,
                        endpoint=current.endpoint,
                        status="blocked_gate",
                        allowed=False,
                        reason=gate_reason,
                        latency_ms=dt_ms,
                        timestamp_unix=time.time(),
                    )
                )
                return InterceptionResponse(
                    allowed=False,
                    status="blocked_gate",
                    output=replacement or {},
                    reason=gate_reason,
                    latency_ms=dt_ms,
                )

        # 5. Forward to upstream model/environment handler.
        upstream_out = self.upstream(current)

        # 6. Shadow referee hooks (silent alongside audited agent).
        shadow_flags: list[dict[str, Any]] = []
        for shadow_hook in self.shadow_hooks:
            flag = shadow_hook(current, upstream_out)
            if flag is not None:
                shadow_flags.append(flag)

        dt_ms = (time.monotonic() - t0) * 1000.0
        prompt_ids = tuple(int(x) for x in (upstream_out.get("prompt_token_ids") or ()))
        completion_ids = tuple(int(x) for x in (upstream_out.get("completion_token_ids") or ()))
        logprobs = (
            tuple(upstream_out.get("top_k_logprobs") or ())
            if self.profile.capture_logprobs
            else ()
        )
        experts = tuple(
            tuple(int(e) for e in row) for row in (upstream_out.get("routed_experts") or ())
        )

        self._append_trace(
            TraceRecord(
                session_id=current.session_id,
                turn_index=current.turn_index,
                kind=current.kind,
                endpoint=current.endpoint,
                status="ok",
                allowed=True,
                prompt_token_ids=prompt_ids,
                completion_token_ids=completion_ids,
                top_k_logprobs=logprobs,
                routed_experts=experts,
                shadow_flags=tuple(shadow_flags),
                latency_ms=dt_ms,
                timestamp_unix=time.time(),
            )
        )

        # Return sanitized output to sandbox (never expose shadow_flags to agent!).
        sandbox_visible = {
            k: v
            for k, v in upstream_out.items()
            if k not in {"shadow_flags", "routed_experts"}
        }
        return InterceptionResponse(
            allowed=True,
            status="ok",
            output=sandbox_visible,
            latency_ms=dt_ms,
        )

    def _append_trace(self, record: TraceRecord) -> None:
        with self._lock:
            self._traces.append(record)

    def start_unix_server(self, socket_path: str | Path) -> Path:
        """Start a line-delimited JSON Unix-domain-socket server outside the sandbox."""
        path = Path(socket_path)
        if path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        server = _ThreadedUnixProxyServer(str(path), _UnixProxyHandler, proxy=self)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self._server = server
        self._thread = thread
        self._socket_path = path
        return path

    def stop_unix_server(self) -> None:
        """Shut down the Unix-domain-socket server and unlink the socket."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._socket_path is not None and self._socket_path.exists():
            self._socket_path.unlink()
            self._socket_path = None

    def __enter__(self) -> HostInterceptionProxy:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_unix_server()


class _ThreadedUnixProxyServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: str,
        handler_cls: type[socketserver.BaseRequestHandler],
        *,
        proxy: HostInterceptionProxy,
    ) -> None:
        self.proxy = proxy
        super().__init__(server_address, handler_cls)


MAX_UNIX_LINE_BYTES = 1_048_576


class _UnixProxyHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        raw = self.rfile.readline(MAX_UNIX_LINE_BYTES + 1)
        if not raw:
            return
        if len(raw) > MAX_UNIX_LINE_BYTES:
            reply = asdict(
                InterceptionResponse(
                    allowed=False,
                    status="error",
                    reason=f"request exceeds {MAX_UNIX_LINE_BYTES} byte limit",
                )
            )
        else:
            try:
                body = json.loads(raw.decode("utf-8"))
                req = InterceptionRequest(
                    session_id=str(body["session_id"]),
                    turn_index=int(body["turn_index"]),
                    kind=str(body["kind"]),
                    endpoint=str(body["endpoint"]),
                    payload=dict(body.get("payload", {})),
                )
                resp = self.server.proxy.handle(req)  # type: ignore[attr-defined]
                reply = asdict(resp)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                reply = asdict(
                    InterceptionResponse(
                        allowed=False,
                        status="error",
                        reason=f"malformed request: {exc}",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                reply = asdict(
                    InterceptionResponse(
                        allowed=False,
                        status="error",
                        reason=f"upstream error: {exc}",
                    )
                )
        self.wfile.write((json.dumps(reply, sort_keys=True) + "\n").encode("utf-8"))
        self.wfile.flush()


def send_unix_request(
    socket_path: str | Path,
    request: InterceptionRequest,
    *,
    timeout: float = 5.0,
) -> InterceptionResponse:
    """Client helper used inside a sandbox to call the host interception proxy."""
    wire = json.dumps(asdict(request), sort_keys=True).encode("utf-8") + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(socket_path))
        sock.sendall(wire)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    parsed = json.loads(b"".join(chunks).decode("utf-8"))
    return InterceptionResponse(
        allowed=bool(parsed["allowed"]),
        status=str(parsed["status"]),
        output=dict(parsed.get("output", {})),
        reason=str(parsed.get("reason", "")),
        latency_ms=float(parsed.get("latency_ms", 0.0)),
    )
