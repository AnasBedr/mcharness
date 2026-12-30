"""Exercise the generic CLI with a standalone, synthetic classification benchmark.

Run from an environment where mcharness is installed. No model download, API
key, external service, third-party benchmark dependencies, or clinical data is
needed. The output directory must not already exist.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Everything under project/ is independent of McHarness. The labels and
# predictions are fabricated, including one intentionally incorrect answer.
CASES = [
    {"item": "dog", "label": "A"},
    {"item": "apple", "label": "B"},
    {"item": "pear", "label": "B"},
]
PREDICTIONS = {"dog": "A", "apple": "B", "pear": "A"}

EVALUATOR = """\
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser()
parser.add_argument("--base-url", required=True)
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()

cases = json.loads(Path("cases.json").read_text())
correct = parsed = 0
for case in cases:
    payload = {
        "model": "synthetic-classifier",
        "messages": [{
            "role": "user",
            "content": "A=animal, B=fruit. Classify: " + case["item"],
        }],
        "temperature": 0,
    }
    request = Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=15) as response:
        reply = json.load(response)
    answer = reply["choices"][0]["message"]["content"].strip()
    parsed += answer in ("A", "B")
    correct += answer == case["label"]

summary = {
    "cases": len(cases),
    "parsed": parsed,
    "correct": correct,
    "accuracy": correct / len(cases),
}
args.out.write_text(json.dumps(summary, indent=2) + "\\n")
print(json.dumps(summary))
"""


class StubModelServer(BaseHTTPRequestHandler):
    """Local mock of an OpenAI-compatible chat completion service."""

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][-1]["content"]
            answer = PREDICTIONS[prompt.rsplit(": ", 1)[-1]]
        except (KeyError, ValueError, TypeError, IndexError, AttributeError):
            self.send_error(400)
            return
        reply = {
            "id": "chatcmpl-synthetic",
            "object": "chat.completion",
            "model": "synthetic-classifier",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
        }
        raw = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def run_demo(out: Path) -> None:
    """Build an external project, run the CLI and verify aggregate artifacts."""
    executable = shutil.which("mcharness")
    if executable is None:
        raise RuntimeError("Install mcharness in the active environment first.")

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    project = out / "project"
    artifacts = out / "artifacts"
    project.mkdir()
    artifacts.mkdir()
    (project / "evaluate.py").write_text(EVALUATOR)
    (project / "cases.json").write_text(json.dumps(CASES, indent=2) + "\n")

    # The host owns this loopback server. The child is given only the proxy URL.
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubModelServer)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    summary_path = artifacts / "summary.json"
    trace_path = artifacts / "traces.jsonl"
    meta_path = artifacts / "run_meta.json"
    try:
        subprocess.run(
            [
                executable,
                "run",
                "--name", "external-synthetic-demo",
                "--tier", "synthetic",
                "--backend", "subprocess",
                "--workdir", str(project),
                "--with-proxy",
                "--upstream", f"http://127.0.0.1:{port}/v1",
                "--proxy-port", "0",
                "--cache", str(artifacts / "cache.jsonl"),
                "--trace-out", str(trace_path),
                "--meta-out", str(meta_path),
                "--",
                sys.executable, "evaluate.py",
                "--base-url", "{proxy_url}",
                "--out", str(summary_path),
            ],
            check=True,
            timeout=120,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    summary = json.loads(summary_path.read_text())
    expected = {"cases": 3, "parsed": 3, "correct": 2, "accuracy": 2 / 3}
    if summary != expected:
        raise RuntimeError(f"Unexpected synthetic benchmark summary: {summary}")

    metadata = json.loads(meta_path.read_text())
    if (
        metadata.get("returncode") != 0
        or metadata.get("dataset_tier") != "synthetic"
        or metadata.get("backend") != "subprocess"
    ):
        raise RuntimeError("Unexpected recorded execution metadata.")

    trace_summary_path = artifacts / "trace_summary.json"
    with trace_summary_path.open("w") as stream:
        subprocess.run(
            [sys.executable, "-m", "mcharness.trace_summary", str(trace_path)],
            stdout=stream,
            check=True,
            timeout=30,
        )
    trace_summary = json.loads(trace_summary_path.read_text())
    if (
        trace_summary.get("model_call_records") != 3
        or trace_summary.get("confirmed_ok_fraction") != 1.0
    ):
        raise RuntimeError("Expected three successful recorded model calls.")

    for artifact in (summary_path, trace_path, trace_summary_path):
        subprocess.run(
            [executable, "check-export", str(artifact)], check=True, timeout=30
        )

    print("External synthetic benchmark passed.")
    print(json.dumps(summary, indent=2))
    print(f"Artifacts: {artifacts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    run_demo(args.out_dir)


if __name__ == "__main__":
    main()
