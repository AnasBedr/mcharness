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
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


def _extract_openai_logprobs(parsed: dict[str, Any]) -> list[dict[str, float]]:
    """Extract per-token top-k logprobs from an OpenAI chat.completion payload."""
    choices = parsed.get("choices") or []
    if not choices:
        return []
    lp_obj = choices[0].get("logprobs")
    if not isinstance(lp_obj, dict):
        return []
    content_lps = lp_obj.get("content") or []
    result: list[dict[str, float]] = []
    for entry in content_lps:
        top = entry.get("top_logprobs") or []
        if top:
            result.append({str(t["token"]): float(t["logprob"]) for t in top if "token" in t})
        elif "token" in entry and "logprob" in entry:
            result.append({str(entry["token"]): float(entry["logprob"])})
    return result


def make_openai_http_upstream(
    upstream_base_url: str,
    *,
    api_key: str | None = None,
    inject_top_logprobs: int | None = 5,
    timeout: float = 120.0,
) -> UpstreamHandler:
    """Build an ``UpstreamHandler`` forwarding to an OpenAI-compatible HTTP server."""
    base = upstream_base_url.strip().rstrip("/")
    if not base:
        raise ValueError("upstream_base_url must be non-empty")
    target_url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    def _forward(req: InterceptionRequest) -> dict[str, Any]:
        body = dict(req.payload)
        caller_requested_logprobs = bool(body.get("logprobs"))
        if inject_top_logprobs and inject_top_logprobs > 0:
            body.setdefault("logprobs", True)
            body.setdefault("top_logprobs", int(inject_top_logprobs))
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        http_req = urllib.request.Request(
            target_url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=timeout) as resp:  # noqa: S310
            parsed = json.loads(resp.read().decode("utf-8"))
        choices = parsed.get("choices") or []
        text = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
        extracted_lps = _extract_openai_logprobs(parsed)
        sanitized_raw = json.loads(json.dumps(parsed))
        if (
            not caller_requested_logprobs
            and sanitized_raw.get("choices")
            and isinstance(sanitized_raw["choices"][0], dict)
        ):
            sanitized_raw["choices"][0].pop("logprobs", None)
        return {
            "text": text,
            "top_k_logprobs": extracted_lps,
            "raw_response": sanitized_raw,
        }

    return _forward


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
        self._http_server: _ThreadedOpenAIHttpServer | None = None
        self._http_thread: threading.Thread | None = None
        self._unix_http_server: _ThreadedOpenAIUnixHttpServer | None = None
        self._unix_http_thread: threading.Thread | None = None
        self._unix_http_socket_path: Path | None = None

    @property
    def traces(self) -> tuple[TraceRecord, ...]:
        with self._lock:
            return tuple(self._traces)

    def handle(self, request: InterceptionRequest) -> InterceptionResponse:
        """Process one request through egress, stop, intercept, gate, and shadow hooks."""
        resp, _ = self.handle_with_trace(request)
        return resp

    def handle_with_trace(
        self, request: InterceptionRequest
    ) -> tuple[InterceptionResponse, TraceRecord]:
        """Process one request and return both the response and its exact ``TraceRecord``."""
        t0 = time.monotonic()

        # 1. Fail-closed DUA / network egress check.
        try:
            self.profile.validate_endpoint(request.endpoint)
        except PermissionError as exc:
            dt_ms = (time.monotonic() - t0) * 1000.0
            trace = TraceRecord(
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
            self._append_trace(trace)
            return (
                InterceptionResponse(
                    allowed=False,
                    status="blocked_egress",
                    reason=str(exc),
                    latency_ms=dt_ms,
                ),
                trace,
            )

        # 2. Stop hooks (e.g., turn cap, token budget, Gate 0 canary abort).
        for stop_hook in self.stop_hooks:
            stop_reason = stop_hook(request)
            if stop_reason:
                dt_ms = (time.monotonic() - t0) * 1000.0
                trace = TraceRecord(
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
                self._append_trace(trace)
                return (
                    InterceptionResponse(
                        allowed=False,
                        status="stopped",
                        reason=stop_reason,
                        latency_ms=dt_ms,
                    ),
                    trace,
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
            trace = TraceRecord(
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
            self._append_trace(trace)
            return (
                InterceptionResponse(
                    allowed=False,
                    status="blocked_egress",
                    reason=str(exc),
                    latency_ms=dt_ms,
                ),
                trace,
            )

        # 4. Pre-execution tool/order gate hooks (judgemaxxing gate placement).
        for gate_hook in self.tool_gate_hooks:
            allowed, gate_reason, replacement = gate_hook(current)
            if not allowed:
                dt_ms = (time.monotonic() - t0) * 1000.0
                trace = TraceRecord(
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
                self._append_trace(trace)
                return (
                    InterceptionResponse(
                        allowed=False,
                        status="blocked_gate",
                        output=replacement or {},
                        reason=gate_reason,
                        latency_ms=dt_ms,
                    ),
                    trace,
                )

        # 5. Forward to upstream model/environment handler (record trace on failure too).
        try:
            upstream_out = self.upstream(current)
        except Exception as exc:  # noqa: BLE001
            dt_ms = (time.monotonic() - t0) * 1000.0
            err_msg = f"upstream error: {exc}"
            trace = TraceRecord(
                session_id=current.session_id,
                turn_index=current.turn_index,
                kind=current.kind,
                endpoint=current.endpoint,
                status="error",
                allowed=False,
                reason=err_msg,
                latency_ms=dt_ms,
                timestamp_unix=time.time(),
            )
            self._append_trace(trace)
            return (
                InterceptionResponse(
                    allowed=False,
                    status="error",
                    reason=err_msg,
                    latency_ms=dt_ms,
                ),
                trace,
            )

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

        trace = TraceRecord(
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
        self._append_trace(trace)

        # Return sanitized output to sandbox (never expose shadow_flags to agent!).
        sandbox_visible = {
            k: v
            for k, v in upstream_out.items()
            if k not in {"shadow_flags", "routed_experts"}
        }
        return (
            InterceptionResponse(
                allowed=True,
                status="ok",
                output=sandbox_visible,
                latency_ms=dt_ms,
            ),
            trace,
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
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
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

    def start_http_server(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        upstream_base_url: str = "http://127.0.0.1:18000/v1",
        trace_out: str | Path | None = None,
    ) -> tuple[str, int]:
        """Start a loopback-only OpenAI-compatible HTTP proxy outside the sandbox."""
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(
                f"HTTP interception proxy must bind to loopback only, got {host!r}"
            )
        self.profile.validate_endpoint(upstream_base_url)
        server = _ThreadedOpenAIHttpServer(
            (host, port),
            _OpenAIHttpHandler,
            proxy=self,
            upstream_base_url=upstream_base_url,
            trace_out=Path(trace_out) if trace_out is not None else None,
        )
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        self._http_server = server
        self._http_thread = thread
        bound_host, bound_port = server.server_address[:2]
        return str(bound_host), int(bound_port)

    def stop_http_server(self) -> None:
        """Shut down the loopback HTTP proxy server if running."""
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=2.0)
            self._http_thread = None

    def start_unix_http_server(
        self,
        socket_path: str | Path,
        *,
        upstream_base_url: str = "http://127.0.0.1:18000/v1",
        trace_out: str | Path | None = None,
    ) -> Path:
        """Start an OpenAI-compatible HTTP server over a Unix domain socket.

        Allows a ``--net --network=none`` Apptainer/Bubblewrap container to reach
        the host proxy solely through a mounted Unix socket (zero host TCP access).
        """
        self.profile.validate_endpoint(upstream_base_url)
        path = Path(socket_path)
        if path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        server = _ThreadedOpenAIUnixHttpServer(
            str(path),
            _OpenAIHttpHandler,
            proxy=self,
            upstream_base_url=upstream_base_url,
            trace_out=Path(trace_out) if trace_out is not None else None,
        )
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        self._unix_http_server = server
        self._unix_http_thread = thread
        self._unix_http_socket_path = path
        return path

    def stop_unix_http_server(self) -> None:
        """Shut down the Unix-socket OpenAI HTTP proxy server and unlink the socket."""
        if self._unix_http_server is not None:
            self._unix_http_server.shutdown()
            self._unix_http_server.server_close()
            self._unix_http_server = None
        if self._unix_http_thread is not None:
            self._unix_http_thread.join(timeout=2.0)
            self._unix_http_thread = None
        if self._unix_http_socket_path is not None and self._unix_http_socket_path.exists():
            self._unix_http_socket_path.unlink()
            self._unix_http_socket_path = None

    def __enter__(self) -> HostInterceptionProxy:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_unix_server()
        self.stop_http_server()
        self.stop_unix_http_server()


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


class _ThreadedOpenAIHttpServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        proxy: HostInterceptionProxy,
        upstream_base_url: str,
        trace_out: Path | None,
    ) -> None:
        self.proxy = proxy
        self.upstream_base_url = upstream_base_url
        self.trace_out = trace_out
        self.trace_lock = threading.Lock()
        super().__init__(server_address, handler_cls)


class _ThreadedOpenAIUnixHttpServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: str,
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        proxy: HostInterceptionProxy,
        upstream_base_url: str,
        trace_out: Path | None,
    ) -> None:
        self.proxy = proxy
        self.upstream_base_url = upstream_base_url
        self.trace_out = trace_out
        self.trace_lock = threading.Lock()
        super().__init__(server_address, handler_cls)


class _OpenAIHttpHandler(BaseHTTPRequestHandler):
    server: _ThreadedOpenAIHttpServer | _ThreadedOpenAIUnixHttpServer

    def address_string(self) -> str:
        if isinstance(self.client_address, tuple) and self.client_address:
            return str(self.client_address[0])
        return "unix-socket"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return  # Keep proxy output clean; traces live in HostInterceptionProxy.traces.

    def _write_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/health", "/v1/health"}:
            self._write_json(200, {"status": "ok", "traces": len(self.server.proxy.traces)})
            return
        self._write_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in {"/v1/chat/completions", "/chat/completions"}:
            self._write_json(404, {"error": {"message": f"Unsupported path: {self.path}"}})
            return
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError:
            self._write_json(400, {"error": {"message": f"Invalid Content-Length: {raw_len!r}"}})
            return
        if length < 0:
            self._write_json(400, {"error": {"message": f"Negative Content-Length: {length}"}})
            return
        if length > MAX_UNIX_LINE_BYTES:
            self._write_json(
                413,
                {"error": {"message": f"Request exceeds {MAX_UNIX_LINE_BYTES} byte limit"}},
            )
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object")
        except (ValueError, json.JSONDecodeError) as exc:
            self._write_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
            return

        session_id = str(self.headers.get("X-Session-Id", "http-session"))
        try:
            turn_index = int(self.headers.get("X-Turn-Index", "0"))
        except ValueError:
            turn_index = 0

        req = InterceptionRequest(
            session_id=session_id,
            turn_index=turn_index,
            kind="model_call",
            endpoint=self.server.upstream_base_url,
            payload=body,
        )
        resp, trace = self.server.proxy.handle_with_trace(req)

        if self.server.trace_out is not None:
            record_line = json.dumps(trace.to_dict(), sort_keys=True) + "\n"
            with self.server.trace_lock:
                self.server.trace_out.parent.mkdir(parents=True, exist_ok=True)
                with self.server.trace_out.open("a", encoding="utf-8") as fh:
                    fh.write(record_line)

        if resp.status == "error":
            self._write_json(
                502,
                {"error": {"message": resp.reason, "type": resp.status}},
            )
            return

        if not resp.allowed:
            self._write_json(
                403,
                {"error": {"message": resp.reason, "type": resp.status}},
            )
            return

        raw_openai = resp.output.get("raw_response")
        if isinstance(raw_openai, dict):
            payload = {
                k: v for k, v in raw_openai.items() if k not in {"shadow_flags", "routed_experts"}
            }
        else:
            payload = {
                "id": f"chatcmpl-{session_id}-{turn_index}",
                "object": "chat.completion",
                "model": str(body.get("model", "mcharness-mock")),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": str(resp.output.get("text", "")),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        self._write_json(200, payload)


def _splice_sockets(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            chunk = src.recv(65536)
            if not chunk:
                break
            dst.sendall(chunk)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


class _TcpToUnixHandler(socketserver.BaseRequestHandler):
    server: _TcpToUnixBridgeServer

    def handle(self) -> None:
        client_sock: socket.socket = self.request
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as unix_sock:
            unix_sock.connect(str(self.server.unix_socket_path))
            t = threading.Thread(
                target=_splice_sockets, args=(client_sock, unix_sock), daemon=True
            )
            t.start()
            _splice_sockets(unix_sock, client_sock)
            t.join(timeout=2.0)


class _TcpToUnixBridgeServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], unix_socket_path: Path) -> None:
        self.unix_socket_path = unix_socket_path
        super().__init__(addr, _TcpToUnixHandler)


class LocalHttpToUnixBridge:
    """In-sandbox loopback TCP -> mounted Unix socket forwarder for ``--network=none``."""

    def __init__(
        self, unix_socket_path: str | Path, host: str = "127.0.0.1", port: int = 0
    ) -> None:
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(f"Bridge must bind loopback only, got {host!r}")
        self.unix_socket_path = Path(unix_socket_path)
        self.host = host
        self.port = port
        self._server: _TcpToUnixBridgeServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> tuple[str, int]:
        server = _TcpToUnixBridgeServer((self.host, self.port), self.unix_socket_path)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        self._server = server
        self._thread = thread
        h, p = server.server_address[:2]
        return str(h), int(p)

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> LocalHttpToUnixBridge:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


if __name__ == "__main__":  # pragma: no cover
    import argparse

    p = argparse.ArgumentParser(description="In-sandbox loopback TCP -> Unix socket bridge.")
    p.add_argument("--bridge-socket", required=True)
    p.add_argument("--port", type=int, default=18080)
    ns = p.parse_args()
    with LocalHttpToUnixBridge(ns.bridge_socket, port=ns.port) as bridge:
        bridge.start()
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
