"""Cache and trace files from credentialed runs are private to their owner."""

from __future__ import annotations

import json
import os
import tempfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from mcharness.config import DatasetTier, IsolationProfile
from mcharness.proxy import HostInterceptionProxy, LocalHttpToUnixBridge


@pytest.fixture(autouse=True)
def common_umask() -> Iterator[None]:
    old = os.umask(0o022)
    yield
    os.umask(old)


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def _proxy(tier: DatasetTier, cache: Path) -> HostInterceptionProxy:
    return HostInterceptionProxy(
        IsolationProfile(name="files", dataset_tier=tier),
        upstream=lambda _: {"text": "reply"},
        cache_path=cache,
    )


def _post(base_url: str) -> None:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps({"model": "m", "messages": []}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200


@pytest.mark.parametrize(
    ("tier", "expected"),
    [
        (DatasetTier.CREDENTIALED, 0o600),
        (DatasetTier.OPEN_ACCESS, 0o644),
        (DatasetTier.SYNTHETIC, 0o644),
    ],
)
def test_file_modes_over_http(tmp_path: Path, tier: DatasetTier, expected: int) -> None:
    cache, trace = tmp_path / "out" / "cache.jsonl", tmp_path / "out" / "trace.jsonl"
    with _proxy(tier, cache) as proxy:
        host, port = proxy.start_http_server(trace_out=trace)
        _post(f"http://{host}:{port}")
    for path in (cache, trace):
        assert _mode(path) == expected
        assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_existing_files_are_restricted_before_serving_over_unix_socket(tmp_path: Path) -> None:
    cache, trace = tmp_path / "cache.jsonl", tmp_path / "trace.jsonl"
    old_row = '{"cache_key": "old", "response": {}}\n'
    for path in (cache, trace):
        path.write_text(old_row, encoding="utf-8")
        assert _mode(path) == 0o644
    with tempfile.TemporaryDirectory() as sock_dir, _proxy(DatasetTier.CREDENTIALED, cache) as p:
        sock = p.start_unix_http_server(Path(sock_dir) / "p.sock", trace_out=trace)
        assert _mode(cache) == _mode(trace) == 0o600

        # Files deleted mid-run are recreated private.
        trace.unlink()
        with LocalHttpToUnixBridge(sock, host="127.0.0.1", port=0) as bridge:
            host, port = bridge.start()
            _post(f"http://{host}:{port}")
    assert _mode(cache) == _mode(trace) == 0o600
    assert cache.read_text(encoding="utf-8").startswith(old_row)


def test_refuses_file_that_cannot_be_restricted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache = tmp_path / "cache.jsonl"
    cache.write_text("", encoding="utf-8")

    def _not_owner(fd: int, mode: int) -> None:
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr(os, "fchmod", _not_owner)
    with pytest.raises(PermissionError, match="can be accessed by other users"):
        _proxy(DatasetTier.CREDENTIALED, cache)
