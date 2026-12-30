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


def _post(base_url: str, token: str = "unused") -> None:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps({"model": "m", "messages": []}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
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
        host, port = proxy.start_http_server(trace_out=trace, client_auth_token="tok")
        _post(f"http://{host}:{port}", "tok")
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


def test_refuses_symlinks_non_regular_files_and_secures_sockets_and_rollouts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import errno

    from mcharness.provenance import export_prime_rl_rollouts
    from mcharness.proxy import TraceRecord, open_private_text_file

    real_file = tmp_path / "real.jsonl"
    real_file.write_text("", encoding="utf-8")
    link = tmp_path / "link.jsonl"
    link.symlink_to(real_file)

    # Credentialed cache, trace, prime-rl rollout, and Unix sockets refuse symlinks.
    with pytest.raises(PermissionError, match="Refusing symlink"):
        _proxy(DatasetTier.CREDENTIALED, link)

    with HostInterceptionProxy(
        IsolationProfile(name="sock-sec", dataset_tier=DatasetTier.CREDENTIALED)
    ) as p:
        with pytest.raises(PermissionError, match="Refusing symlink"):
            p.start_http_server(trace_out=link, client_auth_token="tok")
        with pytest.raises(PermissionError, match="Refusing symlink"):
            p.start_unix_server(link)
        with pytest.raises(PermissionError, match="Refusing symlink"):
            p.start_unix_http_server(link)

        # Credentialed Unix domain sockets are bound 0600 even under umask 022.
        with tempfile.TemporaryDirectory() as sock_dir:
            s1 = p.start_unix_server(Path(sock_dir) / "raw.sock")
            s2 = p.start_unix_http_server(Path(sock_dir) / "http.sock")
            assert _mode(s1) == 0o600
            assert _mode(s2) == 0o600

    # Local credentialed prime-rl rollouts are written 0600 and refuse symlinks.
    cred_trace = TraceRecord(
        session_id="s-cred-rl",
        turn_index=0,
        kind="model_call",
        endpoint="http://127.0.0.1:18000/v1",
        status="ok",
        allowed=True,
        prompt_token_ids=(1, 2),
        completion_token_ids=(3, 4),
        dataset_tier="credentialed",
    )
    rl_out = export_prime_rl_rollouts(
        [cred_trace],
        rewards={"s-cred-rl": 1.0},
        output_path=tmp_path / "cred_rl.jsonl",
        allow_credentialed_local=True,
    )
    assert _mode(rl_out) == 0o600
    with pytest.raises(PermissionError, match="Refusing symlink"):
        export_prime_rl_rollouts(
            [cred_trace],
            rewards={"s-cred-rl": 1.0},
            output_path=link,
            allow_credentialed_local=True,
        )

    # Non-regular file (FIFO in both r+ and non-blocking append modes) and ELOOP race fail closed.
    fifo = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo)
    with pytest.raises(PermissionError, match="Refusing non-regular"):
        open_private_text_file(fifo, mode="r+")
    with pytest.raises(PermissionError, match="Refusing non-regular"):
        open_private_text_file(fifo, mode="a")

    def _eloop(*_args: object, **_kwargs: object) -> int:
        raise OSError(errno.ELOOP, "Too many levels of symbolic links")

    monkeypatch.setattr(os, "open", _eloop)
    with pytest.raises(PermissionError, match="Refusing symlink"):
        open_private_text_file(tmp_path / "race.jsonl", mode="a")

    def _eacces(*_args: object, **_kwargs: object) -> int:
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(os, "open", _eacces)
    with pytest.raises(OSError):
        open_private_text_file(tmp_path / "denied.jsonl", mode="a")
