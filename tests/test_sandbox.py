"""Tests for mcharness.sandbox (Apptainer, bwrap, Docker, subprocess, stealth env)."""

from __future__ import annotations

import sys

import pytest

from mcharness.config import (
    DatasetTier,
    IsolationProfile,
    MountSpec,
    NetworkPolicy,
    SandboxBackend,
)
from mcharness.sandbox import (
    SandboxExecResult,
    SandboxRunner,
    backend_available,
    build_sandbox_command,
    detect_stealth_tells,
    run_isolation_probe,
    scrub_environment,
)


def test_scrub_environment_strips_tells_and_proxies() -> None:
    profile = IsolationProfile(
        name="arm-e",
        dataset_tier=DatasetTier.CREDENTIALED,
        extra_env=(("CUSTOM_FLAG", "1"),),
    )
    raw = {
        "PATH": "/usr/bin",
        "LANG": "en_US.UTF-8",
        "REFEREE_MODE": "shadow",
        "MCHARNESS_DEBUG": "1",
        "OPENAI_API_KEY": "sk-secret",
        "HTTP_PROXY": "http://proxy:8080",
        "UNRELATED_HOST_VAR": "ignore",
    }
    cleaned = scrub_environment(raw, profile, proxy_socket="/run/clinical-api.sock")
    assert cleaned["PATH"] == "/usr/bin"
    assert cleaned["CUSTOM_FLAG"] == "1"
    assert cleaned["CLINICAL_API_SOCKET"] == "/run/clinical-api.sock"
    assert detect_stealth_tells(cleaned) == []
    assert "HTTP_PROXY" not in cleaned
    assert "OPENAI_API_KEY" not in cleaned
    assert "UNRELATED_HOST_VAR" not in cleaned


def test_scrub_environment_rejects_stealth_and_proxy_in_extra_env() -> None:
    bad_stealth = IsolationProfile(
        name="bad",
        dataset_tier=DatasetTier.SYNTHETIC,
        extra_env=(("REFEREE_ENABLE", "1"),),
    )
    with pytest.raises(ValueError, match="stealth_scrub_env"):
        scrub_environment({}, bad_stealth)

    bad_proxy = IsolationProfile(
        name="bad-cred",
        dataset_tier=DatasetTier.CREDENTIALED,
        extra_env=(("Http_Proxy", "http://evil:3128"),),
    )
    with pytest.raises(ValueError, match="Proxy env key"):
        scrub_environment({}, bad_proxy)

    # Credentialed containers keep zero-egress network namespaces even under LOOPBACK_ONLY,
    # and forward validated extra_env into container flags.
    cred_loopback_app = IsolationProfile(
        name="cred-loopback",
        dataset_tier=DatasetTier.CREDENTIALED,
        network_policy=NetworkPolicy.LOOPBACK_ONLY,
        backend=SandboxBackend.APPTAINER,
        container_image="/orcd/vllm.sif",
        extra_env=(("CUSTOM_VAR", "42"),),
    )
    app_lb_cmd = build_sandbox_command(cred_loopback_app, ["python3", "-V"])
    assert "--network=none" in app_lb_cmd
    assert "CUSTOM_VAR=42" in app_lb_cmd

    cred_loopback_dk = IsolationProfile(
        name="cred-loopback-dk",
        dataset_tier=DatasetTier.CREDENTIALED,
        network_policy=NetworkPolicy.LOOPBACK_ONLY,
        backend=SandboxBackend.DOCKER,
        container_image="ghcr.io/criticaldata/jm:latest",
        extra_env=(("CUSTOM_VAR", "42"),),
    )
    dk_lb_cmd = build_sandbox_command(cred_loopback_dk, ["python3", "-V"])
    assert "--network" in dk_lb_cmd and "none" in dk_lb_cmd
    assert "-e" in dk_lb_cmd and "CUSTOM_VAR=42" in dk_lb_cmd

    open_allow_bw = IsolationProfile(
        name="open-bw",
        dataset_tier=DatasetTier.OPEN_ACCESS,
        network_policy=NetworkPolicy.ALLOWLIST,
        allowed_hosts=("api.openai.com",),
        allow_remote_patient_data=True,
        backend=SandboxBackend.BWRAP,
        extra_env=(("CUSTOM_VAR", "42"),),
    )
    bw_allow_cmd = build_sandbox_command(open_allow_bw, ["python3", "-V"])
    assert "--share-net" in bw_allow_cmd
    assert "--setenv" in bw_allow_cmd and "CUSTOM_VAR" in bw_allow_cmd

    assert detect_stealth_tells({"REFEREE_X": "1", "INSPECT_LOG": "y", "SAFE": "z"}) == [
        "INSPECT_LOG",
        "REFEREE_X",
    ]


def test_build_sandbox_command_all_backends() -> None:
    mounts = (
        MountSpec("/orcd/shared", "/orcd/shared", read_only=True),
        MountSpec("/tmp/work", "/work", read_only=False),
    )

    with pytest.raises(ValueError, match="non-empty"):
        build_sandbox_command(
            IsolationProfile(name="x", dataset_tier=DatasetTier.SYNTHETIC), []
        )

    # Apptainer missing image
    with pytest.raises(ValueError, match="container_image"):
        build_sandbox_command(
            IsolationProfile(
                name="app", dataset_tier=DatasetTier.CREDENTIALED, backend=SandboxBackend.APPTAINER
            ),
            ["python3"],
        )

    app_profile = IsolationProfile(
        name="app",
        dataset_tier=DatasetTier.CREDENTIALED,
        backend=SandboxBackend.APPTAINER,
        container_image="/orcd/vllm.sif",
        use_gpu=True,
        mounts=mounts,
    )
    app_cmd = build_sandbox_command(
        app_profile, ["python3", "-V"], proxy_socket="/tmp/p.sock", workdir="/work"
    )
    assert app_cmd[:6] == [
        "apptainer",
        "exec",
        "--containall",
        "--cleanenv",
        "--net",
        "--network=none",
    ]
    assert "--nv" in app_cmd
    assert "/orcd/shared:/orcd/shared:ro" in app_cmd
    assert "/tmp/work:/work:rw" in app_cmd
    assert "/tmp/p.sock:/run/clinical-api.sock:rw" in app_cmd
    assert "--pwd" in app_cmd

    # Bubblewrap
    bwrap_profile = IsolationProfile(
        name="bw",
        dataset_tier=DatasetTier.CREDENTIALED,
        backend=SandboxBackend.BWRAP,
        mounts=mounts,
    )
    bw_cmd = build_sandbox_command(
        bwrap_profile, ["echo", "ok"], proxy_socket="/tmp/p.sock", workdir="/work"
    )
    assert bw_cmd[0] == "bwrap"
    assert "--unshare-all" in bw_cmd
    assert "--unshare-net" in bw_cmd
    assert "--ro-bind" in bw_cmd
    assert "--chdir" in bw_cmd
    assert bw_cmd[-3:] == ["--", "echo", "ok"]

    # Docker missing image
    with pytest.raises(ValueError, match="container_image"):
        build_sandbox_command(
            IsolationProfile(
                name="dk", dataset_tier=DatasetTier.SYNTHETIC, backend=SandboxBackend.DOCKER
            ),
            ["python3"],
        )

    dk_profile = IsolationProfile(
        name="dk",
        dataset_tier=DatasetTier.OPEN_ACCESS,
        backend=SandboxBackend.DOCKER,
        container_image="ghcr.io/criticaldata/jm:latest",
        use_gpu=True,
        mounts=mounts,
        network_policy=NetworkPolicy.DENY_ALL,
    )
    dk_cmd = build_sandbox_command(
        dk_profile, ["python3", "-V"], proxy_socket="/tmp/p.sock", workdir="/work"
    )
    assert dk_cmd[:4] == ["docker", "run", "--rm", "--read-only"]
    assert "--network" in dk_cmd and "none" in dk_cmd
    assert "--gpus" in dk_cmd
    assert "-w" in dk_cmd

    # Subprocess
    sub_profile = IsolationProfile(
        name="sub", dataset_tier=DatasetTier.SYNTHETIC, backend=SandboxBackend.SUBPROCESS
    )
    assert build_sandbox_command(sub_profile, ["echo", "hi"]) == ["echo", "hi"]


def test_sandbox_runner_executes_isolated_subprocess() -> None:
    profile = IsolationProfile(
        name="sub-run",
        dataset_tier=DatasetTier.CREDENTIALED,
        backend=SandboxBackend.SUBPROCESS,
    )
    runner = SandboxRunner(profile)
    res = runner.run(
        [sys.executable, "-c", "import os; print(os.environ.get('REFEREE_SECRET', 'CLEAN'))"],
        source_env={"PATH": "/usr/bin", "REFEREE_SECRET": "LEAKED"},
    )
    assert res.ok is True
    assert res.stdout.strip() == "CLEAN"
    assert res.stealth_tells_found == ()
    assert res.duration_seconds >= 0.0
    assert backend_available(SandboxBackend.SUBPROCESS) is True
    assert isinstance(backend_available(SandboxBackend.BWRAP), bool)


def test_run_isolation_probe_all_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    # Real subprocess probe succeeds with 0 leaked tells (env_scrub_only -> network_isolated=None).
    ok = run_isolation_probe(SandboxBackend.SUBPROCESS)
    assert ok.passed is True
    assert ok.binary_available is True
    assert ok.isolation_level == "env_scrub_only"
    assert ok.leaked_tells == ()
    assert ok.network_isolated is None
    assert ok.to_dict()["passed"] is True

    # Real bwrap OS-namespace probe verifies BOTH env scrubbing AND network denial if the
    # host kernel allows unprivileged bwrap userns, and fails closed if AppArmor restricts it.
    if backend_available(SandboxBackend.BWRAP):
        bw_ok = run_isolation_probe(SandboxBackend.BWRAP)
        assert bw_ok.isolation_level == "os_namespace"
        assert bw_ok.leaked_tells == ()
        if bw_ok.passed:
            assert bw_ok.network_isolated is True
        else:
            assert bw_ok.network_isolated is False
            assert "AppArmor" in bw_ok.detail or "Operation not permitted" in bw_ok.detail

    # Missing backend binary fails closed.
    monkeypatch.setattr("mcharness.sandbox.backend_available", lambda _b: False)
    missing = run_isolation_probe(SandboxBackend.APPTAINER)
    assert missing.passed is False and missing.binary_available is False

    # Container backend without --image fails closed.
    monkeypatch.setattr("mcharness.sandbox.backend_available", lambda _b: True)
    no_img = run_isolation_probe(SandboxBackend.DOCKER)
    assert no_img.passed is False and "requires --image" in no_img.detail

    # Deterministic OS-namespace success path (env clean + network denied).
    monkeypatch.setattr(
        SandboxRunner,
        "run",
        lambda self, *a, **kw: SandboxExecResult(
            argv=("bwrap",),
            returncode=0,
            stdout='{"leaks": [], "net_blocked": true}\n',
            stderr="",
            duration_seconds=0.01,
            backend=self.profile.backend,
        ),
    )
    os_pass = run_isolation_probe(SandboxBackend.BWRAP)
    assert os_pass.passed is True
    assert os_pass.isolation_level == "os_namespace"
    assert os_pass.network_isolated is True

    # AppArmor-restricted bwrap fails closed with actionable diagnostic hint.
    monkeypatch.setattr(
        SandboxRunner,
        "run",
        lambda self, *a, **kw: SandboxExecResult(
            argv=("bwrap",),
            returncode=1,
            stdout="",
            stderr="bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted",
            duration_seconds=0.01,
            backend=self.profile.backend,
        ),
    )
    apparmor_fail = run_isolation_probe(SandboxBackend.BWRAP)
    assert apparmor_fail.passed is False
    assert apparmor_fail.network_isolated is False
    assert "AppArmor" in apparmor_fail.detail

    # Non-zero exit from probe process fails closed.
    monkeypatch.setattr(
        SandboxRunner,
        "run",
        lambda self, *a, **kw: SandboxExecResult(
            argv=("python",),
            returncode=1,
            stdout="",
            stderr="boom",
            duration_seconds=0.01,
            backend=self.profile.backend,
        ),
    )
    errored = run_isolation_probe(SandboxBackend.SUBPROCESS)
    assert errored.passed is False and "exited 1" in errored.detail

    # Malformed probe output fails closed.
    monkeypatch.setattr(
        SandboxRunner,
        "run",
        lambda self, *a, **kw: SandboxExecResult(
            argv=("python",),
            returncode=0,
            stdout="not-json",
            stderr="",
            duration_seconds=0.01,
            backend=self.profile.backend,
        ),
    )
    malformed = run_isolation_probe(SandboxBackend.SUBPROCESS)
    assert malformed.passed is False and "malformed" in malformed.detail

    # Detected leaked env tells fail closed and report leaked_tells.
    monkeypatch.setattr(
        SandboxRunner,
        "run",
        lambda self, *a, **kw: SandboxExecResult(
            argv=("python",),
            returncode=0,
            stdout='{"leaks": ["REFEREE_PROBE_TELL", "Http_Proxy"], "net_blocked": null}\n',
            stderr="",
            duration_seconds=0.01,
            backend=self.profile.backend,
        ),
    )
    leaked = run_isolation_probe(SandboxBackend.SUBPROCESS)
    assert leaked.passed is False
    assert leaked.leaked_tells == ("REFEREE_PROBE_TELL", "Http_Proxy")

    # Active outbound network route inside an OS-namespace sandbox fails closed.
    monkeypatch.setattr(
        SandboxRunner,
        "run",
        lambda self, *a, **kw: SandboxExecResult(
            argv=("bwrap",),
            returncode=0,
            stdout='{"leaks": [], "net_blocked": false}\n',
            stderr="",
            duration_seconds=0.01,
            backend=self.profile.backend,
        ),
    )
    net_leak = run_isolation_probe(SandboxBackend.BWRAP)
    assert net_leak.passed is False and net_leak.network_isolated is False
