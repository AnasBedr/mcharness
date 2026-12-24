"""Tests for mcharness.config (DUA tiers, endpoint validation, fingerprints)."""

from __future__ import annotations

import pytest

from mcharness.config import (
    DatasetTier,
    IsolationProfile,
    MountSpec,
    NetworkPolicy,
    SandboxBackend,
    is_local_endpoint,
    make_orcd_profile,
    settings_fingerprint,
)


def test_mount_spec_validation() -> None:
    m = MountSpec("/host/data", "/data", read_only=True)
    assert m.read_only is True
    with pytest.raises(ValueError, match="non-empty"):
        MountSpec("", "/data")
    with pytest.raises(ValueError, match="absolute"):
        MountSpec("/host/data", "relative/path")


def test_is_local_endpoint() -> None:
    assert is_local_endpoint("http://127.0.0.1:8000/v1")
    assert is_local_endpoint("https://localhost:8443/v1")
    assert is_local_endpoint("http://[::1]:8000/v1")
    assert is_local_endpoint("unix:///run/clinical-api.sock")
    assert is_local_endpoint("offline://fixtures")
    assert is_local_endpoint("mock://local")
    assert not is_local_endpoint("https://api.openai.com/v1")
    assert not is_local_endpoint("ftp://127.0.0.1/file")


def test_isolation_profile_validation_errors() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        IsolationProfile(name="  ", dataset_tier=DatasetTier.SYNTHETIC)
    with pytest.raises(ValueError, match="memory_limit_mb"):
        IsolationProfile(name="p", dataset_tier=DatasetTier.SYNTHETIC, memory_limit_mb=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        IsolationProfile(name="p", dataset_tier=DatasetTier.SYNTHETIC, timeout_seconds=-1)
    with pytest.raises(ValueError, match="cutoff_minutes"):
        IsolationProfile(name="p", dataset_tier=DatasetTier.SYNTHETIC, cutoff_minutes=-5.0)
    with pytest.raises(ValueError, match="Credentialed"):
        IsolationProfile(
            name="p",
            dataset_tier=DatasetTier.CREDENTIALED,
            allow_remote_patient_data=True,
        )
    with pytest.raises(ValueError, match="zero external allowed_hosts"):
        IsolationProfile(
            name="p",
            dataset_tier=DatasetTier.CREDENTIALED,
            network_policy=NetworkPolicy.ALLOWLIST,
            allowed_hosts=("api.openai.com",),
        )
    with pytest.raises(ValueError, match="at least one allowed_host"):
        IsolationProfile(
            name="p",
            dataset_tier=DatasetTier.OPEN_ACCESS,
            network_policy=NetworkPolicy.ALLOWLIST,
        )


def test_validate_endpoint_tiers() -> None:
    cred = IsolationProfile(name="mimic", dataset_tier=DatasetTier.CREDENTIALED)
    cred.validate_endpoint("http://127.0.0.1:18000/v1")
    cred.validate_endpoint("unix:///run/clinical-api.sock")
    with pytest.raises(PermissionError, match="credentialed"):
        cred.validate_endpoint("https://api.openai.com/v1")

    open_no_opt = IsolationProfile(
        name="eicu",
        dataset_tier=DatasetTier.OPEN_ACCESS,
        network_policy=NetworkPolicy.ALLOWLIST,
        allowed_hosts=("api.openai.com",),
        allow_remote_patient_data=False,
    )
    with pytest.raises(PermissionError, match="allow_remote_patient_data"):
        open_no_opt.validate_endpoint("https://api.openai.com/v1")

    open_deny = IsolationProfile(
        name="eicu-deny",
        dataset_tier=DatasetTier.OPEN_ACCESS,
        network_policy=NetworkPolicy.DENY_ALL,
        allow_remote_patient_data=True,
    )
    with pytest.raises(PermissionError, match="network_policy=deny_all"):
        open_deny.validate_endpoint("https://api.openai.com/v1")

    open_allowed = IsolationProfile(
        name="eicu-allow",
        dataset_tier=DatasetTier.OPEN_ACCESS,
        network_policy=NetworkPolicy.ALLOWLIST,
        allowed_hosts=("api.openai.com",),
        allow_remote_patient_data=True,
    )
    open_allowed.validate_endpoint("https://api.openai.com/v1/chat/completions")
    with pytest.raises(PermissionError, match="not in allowed_hosts"):
        open_allowed.validate_endpoint("https://evil.example.com/exfil")
    with pytest.raises(PermissionError, match="http/https"):
        open_allowed.validate_endpoint("ftp://api.openai.com/exfil")
    with pytest.raises(PermissionError, match="http/https"):
        open_allowed.validate_endpoint("file://api.openai.com/etc/passwd")


def test_fingerprint_and_orcd_profile() -> None:
    p1 = make_orcd_profile(name="stage1-mimic", dataset_tier=DatasetTier.CREDENTIALED)
    p2 = make_orcd_profile(name="stage1-mimic", dataset_tier=DatasetTier.CREDENTIALED)
    assert p1.fingerprint() == p2.fingerprint()
    assert len(p1.fingerprint()) == 64
    assert p1.backend is SandboxBackend.APPTAINER
    assert p1.mounts[0].read_only is True
    assert settings_fingerprint({"b": 2, "a": 1}) == settings_fingerprint({"a": 1, "b": 2})
