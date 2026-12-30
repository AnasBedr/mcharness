"""Core isolation configuration, DUA data tiers, and settings fingerprinting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class DatasetTier(str, Enum):
    """Data governance tier controlling egress and export strictness."""

    SYNTHETIC = "synthetic"
    OPEN_ACCESS = "open_access"
    CREDENTIALED = "credentialed"


class NetworkPolicy(str, Enum):
    """Outbound network policy enforced on the sandbox boundary."""

    DENY_ALL = "deny_all"
    LOOPBACK_ONLY = "loopback_only"
    ALLOWLIST = "allowlist"


class SandboxBackend(str, Enum):
    """Supported execution isolation backends."""

    APPTAINER = "apptainer"
    BWRAP = "bwrap"
    DOCKER = "docker"
    SUBPROCESS = "subprocess"


_FORBIDDEN_MOUNT_CHARS: tuple[str, ...] = (":", ",", "\n", "\r", "\x00")


@dataclass(frozen=True)
class MountSpec:
    """Explicit host-to-sandbox filesystem bind mount."""

    host_path: str
    sandbox_path: str
    read_only: bool = True

    def __post_init__(self) -> None:
        if not self.host_path or not self.sandbox_path:
            raise ValueError("MountSpec requires non-empty host_path and sandbox_path")
        for label, raw in (("host_path", self.host_path), ("sandbox_path", self.sandbox_path)):
            if any(ch in raw for ch in _FORBIDDEN_MOUNT_CHARS):
                raise ValueError(
                    f"MountSpec.{label} contains forbidden mount delimiter/control char: {raw!r}"
                )
        if not Path(self.sandbox_path).is_absolute():
            raise ValueError(f"sandbox_path must be absolute: {self.sandbox_path!r}")


_LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _has_unsafe_url_syntax(url: str) -> bool:
    """Return True if ``url`` contains ASCII control chars, whitespace, or backslashes."""
    if not url:
        return True
    return any(
        ord(ch) < 0x20 or ord(ch) == 0x7F or ch in ("\\", " ", "\t") for ch in url
    )


def is_local_endpoint(url: str) -> bool:
    """Return True if ``url`` targets loopback or a Unix-socket proxy."""
    if _has_unsafe_url_syntax(url):
        return False
    if url.startswith(("unix://", "offline://", "mock://")):
        return True
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    return (parsed.hostname or "").lower() in _LOCAL_HOSTS


@dataclass(frozen=True)
class IsolationProfile:
    """Declarative isolation contract for a benchmark trial or judgemaxxing arm."""

    name: str
    dataset_tier: DatasetTier
    backend: SandboxBackend = SandboxBackend.APPTAINER
    network_policy: NetworkPolicy = NetworkPolicy.DENY_ALL
    allow_remote_patient_data: bool = False
    allowed_hosts: tuple[str, ...] = ()
    mounts: tuple[MountSpec, ...] = ()
    container_image: str | None = None
    use_gpu: bool = False
    memory_limit_mb: int = 16384
    timeout_seconds: int = 3600
    stealth_scrub_env: bool = True
    capture_logprobs: bool = True
    cutoff_minutes: float = 360.0
    extra_env: tuple[tuple[str, str], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("IsolationProfile.name must be non-empty")
        if self.memory_limit_mb <= 0:
            raise ValueError("memory_limit_mb must be positive")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.cutoff_minutes < 0:
            raise ValueError("cutoff_minutes must be non-negative")
        if self.dataset_tier is DatasetTier.CREDENTIALED:
            if self.allow_remote_patient_data:
                raise ValueError(
                    "Credentialed clinical datasets (e.g., MIMIC-IV, full eICU) "
                    "forbid remote patient data egress."
                )
            if self.network_policy is NetworkPolicy.ALLOWLIST or self.allowed_hosts:
                raise ValueError(
                    "Credentialed datasets require DENY_ALL or LOOPBACK_ONLY "
                    "network policy with zero external allowed_hosts."
                )
        if self.network_policy is NetworkPolicy.ALLOWLIST and not self.allowed_hosts:
            raise ValueError("ALLOWLIST network policy requires at least one allowed_host")
        for host in self.allowed_hosts:
            if (
                not host
                or host != host.strip()
                or any(ch in host for ch in ("/", ":", "@", "\\", " ", "\t", "\n", "\r", "\x00"))
            ):
                raise ValueError(f"Invalid allowed_hosts entry: {host!r}")

    def validate_endpoint(self, url: str) -> None:
        """Fail closed if ``url`` violates the profile's DUA/network contract."""
        if _has_unsafe_url_syntax(url):
            raise PermissionError(
                f"Blocked endpoint {url!r}: contains whitespace, backslash, or control characters."
            )
        if is_local_endpoint(url):
            return
        parsed = urlparse(url)
        if parsed.username is not None or parsed.password is not None:
            raise PermissionError(
                f"Blocked endpoint {url!r}: embedded URL credentials are forbidden."
            )
        if self.dataset_tier is DatasetTier.CREDENTIALED:
            raise PermissionError(
                f"Blocked remote endpoint {url!r}: credentialed clinical data "
                "must stay on local/ORCD compute."
            )
        if self.dataset_tier is DatasetTier.OPEN_ACCESS and not self.allow_remote_patient_data:
            raise PermissionError(
                f"Blocked remote endpoint {url!r}: open-access clinical data requires "
                "explicit allow_remote_patient_data=True."
            )
        if self.network_policy is not NetworkPolicy.ALLOWLIST:
            raise PermissionError(
                f"Blocked remote endpoint {url!r}: network_policy={self.network_policy.value} "
                "disallows outbound remote calls."
            )
        if parsed.scheme not in {"http", "https"}:
            raise PermissionError(
                f"Blocked remote endpoint {url!r}: only http/https schemes are allowed."
            )
        host = (parsed.hostname or "").lower()
        allowed = {h.lower() for h in self.allowed_hosts}
        if host not in allowed:
            raise PermissionError(
                f"Blocked remote endpoint {url!r}: host {host!r} not in allowed_hosts."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a deterministic JSON-compatible dictionary."""
        raw = asdict(self)
        raw["dataset_tier"] = self.dataset_tier.value
        raw["backend"] = self.backend.value
        raw["network_policy"] = self.network_policy.value
        return raw

    def fingerprint(self) -> str:
        """Return a stable SHA-256 settings fingerprint for run grouping."""
        return settings_fingerprint(self.to_dict())


def settings_fingerprint(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 settings fingerprint (AGORA-compatible)."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_orcd_profile(
    *,
    name: str,
    dataset_tier: DatasetTier,
    shared_pool: str = "/orcd/pool/006/lceli_shared",
    work_dir: str = "/tmp/mcharness_work",
    container_image: str = "/orcd/pool/006/lceli_shared/models/gpu-arms/vllm-0.10.2.sif",
    use_gpu: bool = True,
    cutoff_minutes: float = 360.0,
) -> IsolationProfile:
    """Build a standard MIT ORCD Apptainer zero-egress isolation profile."""
    return IsolationProfile(
        name=name,
        dataset_tier=dataset_tier,
        backend=SandboxBackend.APPTAINER,
        network_policy=NetworkPolicy.DENY_ALL,
        allow_remote_patient_data=False,
        mounts=(
            MountSpec(host_path=shared_pool, sandbox_path=shared_pool, read_only=True),
            MountSpec(host_path=work_dir, sandbox_path="/work", read_only=False),
        ),
        container_image=container_image,
        use_gpu=use_gpu,
        cutoff_minutes=cutoff_minutes,
        stealth_scrub_env=True,
        capture_logprobs=True,
    )
