"""Minimal project-agnostic mcharness example (keyless, offline).

Demonstrates how any benchmark or agent project can use mcharness's core API:
1. Build an ``IsolationProfile`` and run a command under stealth env scrubbing
   and host-side OpenAI-compatible proxy interception (``run_command_isolated``).
2. Persist an ID-free result summary and verify it with ``scan_export_file``.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mcharness import (
    DatasetTier,
    SandboxBackend,
    run_command_isolated,
    scan_export_file,
    write_id_free_json,
)


class _StubModelServer(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:  # pragma: no cover
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        reply = {
            "id": "chatcmpl-demo",
            "object": "chat.completion",
            "model": body.get("model", "demo-model"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Final answer: B"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "B",
                                "logprob": -0.05,
                                "top_logprobs": [
                                    {"token": "B", "logprob": -0.05},
                                    {"token": "A", "logprob": -3.10},
                                ],
                            }
                        ]
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        raw = json.dumps(reply).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def run_demo(out_dir: Path) -> dict[str, object]:
    """Run an isolated synthetic benchmark call through the host interception proxy."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubModelServer)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        upstream = f"http://127.0.0.1:{port}/v1"
        trace_path = out_dir / "traces.jsonl"
        cache_path = out_dir / "cache.jsonl"
        meta_path = out_dir / "run_meta.json"
        child_code = (
            "import json, os, urllib.request; "
            "url = os.environ['LOCAL_API_BASE_URL'] + '/chat/completions'; "
            "payload = {'model': 'demo-model', 'messages': [{'role': 'user', 'content': 'ping'}]}; "
            "req = urllib.request.Request(url, data=json.dumps(payload).encode(), "
            "headers={'Content-Type': 'application/json'}); "
            "resp = json.loads(urllib.request.urlopen(req, timeout=5).read().decode()); "
            "print(resp['choices'][0]['message']['content'])"
        )
        result, meta = run_command_isolated(
            [sys.executable, "-c", child_code],
            name="generic-demo",
            tier=DatasetTier.SYNTHETIC,
            backend=SandboxBackend.SUBPROCESS,
            with_proxy=True,
            upstream_url=upstream,
            proxy_port=0,
            trace_out=trace_path,
            cache_path=cache_path,
            meta_out=meta_path,
        )
        summary = {
            "benchmark": "generic-demo",
            "returncode": result.returncode,
            "answer": result.stdout.strip(),
            "stealth_tells_found": list(result.stealth_tells_found),
            "settings_fingerprint": meta.settings_fingerprint,
        }
        summary_path = write_id_free_json(out_dir / "summary.json", summary)
        assert scan_export_file(summary_path) == []
        assert scan_export_file(trace_path) == []
        return summary
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


if __name__ == "__main__":  # pragma: no cover
    with tempfile.TemporaryDirectory(prefix="mcharness_demo_") as tmp:
        print(json.dumps(run_demo(Path(tmp)), indent=2))
