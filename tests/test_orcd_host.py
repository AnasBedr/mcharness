"""Credentialed runs start only on an MIT ORCD compute node."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcharness import hardware, judgemaxxing, provenance, proxy
from mcharness.cli import main
from mcharness.config import DatasetTier, SandboxBackend
from mcharness.h5b import run_h5b_experiment
from mcharness.hardware import is_orcd_compute_node, require_orcd_host_for_tier
from mcharness.judgemaxxing import render_orcd_sbatch, run_arm_isolated
from mcharness.sandbox import SandboxExecResult

REFUSED = "only on MIT ORCD compute nodes"


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record sandbox launches instead of starting anything."""
    seen: list[list[str]] = []

    def _fake_run(self, command, **kwargs):
        seen.append(list(command))
        return SandboxExecResult(
            argv=tuple(command),
            returncode=0,
            stdout="",
            stderr="",
            duration_seconds=0.0,
            backend=self.profile.backend,
        )

    monkeypatch.setattr(judgemaxxing.SandboxRunner, "run", _fake_run)
    return seen


@pytest.mark.parametrize(
    ("hostname", "expected"),
    [
        ("node1806", True),
        ("node1806.inband", True),
        ("NODE1806", True),
        ("node3401-c1", True),
        ("node5500-c1", True),
        ("node5900-c1", True),
        ("NODE5802-C1.inband", True),
        ("login007", False),
        ("login007-c1", False),
        ("dtn001", False),
        ("orcd-login001", False),
        ("my-laptop.local", False),
        ("node18", False),
        ("node18066", False),
        ("node1806-bad", False),
        ("node1806-c", False),
        ("xnode1806", False),
        ("", False),
    ],
)
def test_orcd_compute_node_names(
    monkeypatch: pytest.MonkeyPatch, orcd_host: Path, hostname: str, expected: bool
) -> None:
    monkeypatch.setattr(hardware.socket, "gethostname", lambda: hostname)
    assert is_orcd_compute_node() is expected


def test_node_name_without_orcd_storage_is_refused(orcd_host: Path) -> None:
    """Another cluster with the same node naming is not ORCD."""
    orcd_host.rmdir()
    assert is_orcd_compute_node() is False
    with pytest.raises(PermissionError, match=REFUSED):
        require_orcd_host_for_tier(DatasetTier.CREDENTIALED)


def test_other_tiers_run_on_any_host(laptop_host: None) -> None:
    require_orcd_host_for_tier(DatasetTier.SYNTHETIC)
    require_orcd_host_for_tier(DatasetTier.OPEN_ACCESS)


@pytest.mark.parametrize(
    "backend", [SandboxBackend.APPTAINER, SandboxBackend.BWRAP, SandboxBackend.DOCKER]
)
@pytest.mark.parametrize("profile", [None, "orcd-cpu"])
@pytest.mark.parametrize("source", ["mimic_iv", "eicu_full", "insilico"])
def test_run_arm_refuses_credentialed_off_orcd(
    laptop_host: None,
    launches: list[list[str]],
    backend: SandboxBackend,
    profile: str | None,
    source: str,
) -> None:
    with pytest.raises(PermissionError, match=REFUSED):
        run_arm_isolated("stage1-leak-test", source=source, backend=backend, hardware=profile)
    assert launches == []


def test_run_arm_launches_credentialed_on_orcd(
    orcd_host: Path, launches: list[list[str]]
) -> None:
    result = run_arm_isolated("stage1-leak-test", source="mimic_iv", hardware="orcd-cpu")
    assert result.returncode == 0
    assert len(launches) == 1


@pytest.mark.parametrize("source", ["synthetic", "eicu"])
def test_run_arm_still_launches_open_data_off_orcd(
    laptop_host: None, launches: list[list[str]], source: str
) -> None:
    run_arm_isolated("stage1-leak-test", source=source, backend=SandboxBackend.BWRAP)
    assert len(launches) == 1


def test_run_h5b_refuses_credentialed_off_orcd_before_loading_cases(
    monkeypatch: pytest.MonkeyPatch, laptop_host: None
) -> None:
    def _no_load(**kwargs):  # pragma: no cover
        raise AssertionError("cases must not be loaded")

    monkeypatch.setattr("mcharness.h5b.load_h5b_cases_from_judgemaxxing", _no_load)
    with pytest.raises(PermissionError, match=REFUSED):
        run_h5b_experiment(source="mimic_iv", model="m", base_url="http://127.0.0.1:9/v1")


def test_proxy_serve_refuses_credentialed_off_orcd(
    laptop_host: None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["proxy-serve", "--upstream", "http://127.0.0.1:9/v1", "--source", "mimic_iv"]
    with pytest.raises(PermissionError, match=REFUSED):
        main(argv)
    # --check-only prints the settings without serving anything, so it works anywhere.
    assert main([*argv, "--check-only"]) == 0
    assert "credentialed" in capsys.readouterr().out


def test_proxy_serve_reads_call_cache_only_after_host_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Cached credentialed responses must not be read off ORCD."""
    loaded: list[str] = []

    class _RecordingCache:
        def __init__(self, path, *args, **kwargs) -> None:
            loaded.append(str(path))

    def _stop(self, *args, **kwargs):
        raise RuntimeError("stop before serving")

    monkeypatch.setattr(provenance, "SHA256CallCache", _RecordingCache)
    monkeypatch.setattr(proxy.HostInterceptionProxy, "start_http_server", _stop)
    cache = str(tmp_path / "calls.jsonl")
    argv = [
        "proxy-serve",
        "--upstream",
        "http://127.0.0.1:9/v1",
        "--source",
        "mimic_iv",
        "--client-auth-token",
        "tok",
        "--cache",
        cache,
    ]

    request.getfixturevalue("laptop_host")
    with pytest.raises(PermissionError, match=REFUSED):
        main(argv)
    assert main([*argv, "--check-only"]) == 0
    assert loaded == []

    request.getfixturevalue("orcd_host")
    with pytest.raises(RuntimeError, match="stop before serving"):
        main(argv)
    assert loaded == [cache]


def test_rendering_sbatch_works_off_orcd(laptop_host: None) -> None:
    assert "#SBATCH" in render_orcd_sbatch("stage1-leak-test", source="mimic_iv")
