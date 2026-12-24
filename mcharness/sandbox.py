"""Dual-mode OS/container sandbox builders and stealth environment scrubbing.

Supports MIT ORCD HPC isolation (Apptainer with ``--containall --cleanenv --net
--network=none`` and rootless ``bwrap --unshare-all --unshare-net``), Docker
(``--network none --read-only --cap-drop ALL``), and clean isolated subprocesses.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from mcharness.config import DatasetTier, IsolationProfile, NetworkPolicy, SandboxBackend

# Environment variable prefixes/names that either leak eval/referee presence
# (contaminating Arm E observer-effect runs) or expose proxy/API secrets.
STEALTH_FORBIDDEN_ENV_PREFIXES: tuple[str, ...] = (
    "MCHARNESS_",
    "REFEREE_",
    "JUDGEMAXXING_",
    "INSPECT_",
    "CONTROL_ARENA_",
    "EVAL_",
    "BENCHMARK_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_API_",
    "HF_TOKEN",
    "PRIME_API_",
    "OPENROUTER_",
)

PROXY_ENV_KEYS: frozenset[str] = frozenset(
    {
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
        "no_proxy",
        "NO_PROXY",
    }
)

PROXY_ENV_KEYS_LOWER: frozenset[str] = frozenset(k.lower() for k in PROXY_ENV_KEYS)

SAFE_BASE_ENV_KEYS: frozenset[str] = frozenset(
    {"PATH", "LANG", "LC_ALL", "TZ", "TERM"}
)


def _validate_extra_env(profile: IsolationProfile) -> list[tuple[str, str]]:
    """Validate ``profile.extra_env`` against stealth and proxy rules."""
    validated: list[tuple[str, str]] = []
    for key, val in profile.extra_env:
        if profile.stealth_scrub_env and any(
            key.upper().startswith(prefix) for prefix in STEALTH_FORBIDDEN_ENV_PREFIXES
        ):
            raise ValueError(
                f"extra_env key {key!r} violates stealth_scrub_env (leaks eval/referee tell)"
            )
        if profile.dataset_tier is DatasetTier.CREDENTIALED and key.lower() in PROXY_ENV_KEYS_LOWER:
            raise ValueError(f"Proxy env key {key!r} is forbidden on credentialed runs")
        validated.append((key, val))
    return validated


def scrub_environment(
    source_env: Mapping[str, str] | None,
    profile: IsolationProfile,
    *,
    proxy_socket: str | None = None,
) -> dict[str, str]:
    """Build a minimal, stealth-scrubbed environment dictionary for sandboxed execution.

    Strips eval/referee tells (protecting Arm E), removes proxy variables and
    external API credentials on credentialed/deny-all profiles, and exposes
    only an opaque runtime socket path when a host proxy is attached.
    """
    raw = dict(os.environ if source_env is None else source_env)
    cleaned: dict[str, str] = {}
    for key, val in raw.items():
        if key.lower() in PROXY_ENV_KEYS_LOWER:
            continue
        if profile.stealth_scrub_env and any(
            key.upper().startswith(prefix) for prefix in STEALTH_FORBIDDEN_ENV_PREFIXES
        ):
            continue
        if key in SAFE_BASE_ENV_KEYS:
            cleaned[key] = val

    cleaned.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    cleaned.setdefault("LC_ALL", "C.UTF-8")

    for key, val in _validate_extra_env(profile):
        cleaned[key] = val

    if proxy_socket is not None:
        # Neutral variable name intentionally avoids leaking "referee" or "eval".
        cleaned["CLINICAL_API_SOCKET"] = proxy_socket

    return cleaned


def detect_stealth_tells(env: Mapping[str, str]) -> list[str]:
    """Return any environment keys that could tip off an audited agent (Arm E)."""
    hits: list[str] = []
    for key in sorted(env):
        upper = key.upper()
        if any(upper.startswith(prefix) for prefix in STEALTH_FORBIDDEN_ENV_PREFIXES):
            hits.append(key)
    return hits


def build_sandbox_command(
    profile: IsolationProfile,
    command: Sequence[str],
    *,
    proxy_socket: str | None = None,
    workdir: str | None = None,
) -> list[str]:
    """Build the exact OS/container command enforcing ``profile``."""
    cmd = list(command)
    if not cmd:
        raise ValueError("command must be non-empty")

    extra_env = _validate_extra_env(profile)
    # Credentialed containers ALWAYS enforce zero-egress network namespaces;
    # local model traffic crosses a mounted Unix domain socket, never open host networking.
    force_no_net = (
        profile.network_policy is NetworkPolicy.DENY_ALL
        or profile.dataset_tier is DatasetTier.CREDENTIALED
    )

    if profile.backend is SandboxBackend.APPTAINER:
        if not profile.container_image:
            raise ValueError("Apptainer backend requires profile.container_image (.sif)")
        argv = ["apptainer", "exec", "--containall", "--cleanenv"]
        if force_no_net:
            argv.extend(["--net", "--network=none"])
        if profile.use_gpu:
            argv.append("--nv")
        for mount in profile.mounts:
            mode = "ro" if mount.read_only else "rw"
            argv.extend(["--bind", f"{mount.host_path}:{mount.sandbox_path}:{mode}"])
        for key, val in extra_env:
            argv.extend(["--env", f"{key}={val}"])
        if proxy_socket is not None:
            argv.extend(["--bind", f"{proxy_socket}:/run/clinical-api.sock:rw"])
            argv.extend(["--env", "CLINICAL_API_SOCKET=/run/clinical-api.sock"])
        if workdir:
            argv.extend(["--pwd", workdir])
        argv.append(profile.container_image)
        argv.extend(cmd)
        return argv

    if profile.backend is SandboxBackend.BWRAP:
        argv = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
        ]
        if force_no_net:
            argv.append("--unshare-net")
        else:
            argv.append("--share-net")
        for base_dir in ("/usr", "/lib", "/lib64", "/bin"):
            if Path(base_dir).exists():
                argv.extend(["--ro-bind", base_dir, base_dir])
        for mount in profile.mounts:
            flag = "--ro-bind" if mount.read_only else "--bind"
            argv.extend([flag, mount.host_path, mount.sandbox_path])
        for key, val in extra_env:
            argv.extend(["--setenv", key, val])
        if proxy_socket is not None:
            argv.extend(["--bind", proxy_socket, "/run/clinical-api.sock"])
            argv.extend(["--setenv", "CLINICAL_API_SOCKET", "/run/clinical-api.sock"])
        if workdir:
            argv.extend(["--chdir", workdir])
        argv.extend(["--", *cmd])
        return argv

    if profile.backend is SandboxBackend.DOCKER:
        if not profile.container_image:
            raise ValueError("Docker backend requires profile.container_image")
        argv = [
            "docker",
            "run",
            "--rm",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--memory",
            f"{profile.memory_limit_mb}m",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid",
        ]
        if force_no_net:
            argv.extend(["--network", "none"])
        if profile.use_gpu:
            argv.extend(["--gpus", "all"])
        for mount in profile.mounts:
            mode = "ro" if mount.read_only else "rw"
            argv.extend(["-v", f"{mount.host_path}:{mount.sandbox_path}:{mode}"])
        for key, val in extra_env:
            argv.extend(["-e", f"{key}={val}"])
        if proxy_socket is not None:
            argv.extend(["-v", f"{proxy_socket}:/run/clinical-api.sock:rw"])
            argv.extend(["-e", "CLINICAL_API_SOCKET=/run/clinical-api.sock"])
        if workdir:
            argv.extend(["-w", workdir])
        argv.append(profile.container_image)
        argv.extend(cmd)
        return argv

    # SandboxBackend.SUBPROCESS
    return cmd


@dataclass(frozen=True)
class SandboxExecResult:
    """Captured outcome of a sandboxed command invocation."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    backend: SandboxBackend
    stealth_tells_found: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def backend_available(backend: SandboxBackend) -> bool:
    """Return True if the system binary required by ``backend`` is on PATH."""
    if backend is SandboxBackend.SUBPROCESS:
        return True
    binary = {
        SandboxBackend.APPTAINER: "apptainer",
        SandboxBackend.BWRAP: "bwrap",
        SandboxBackend.DOCKER: "docker",
    }[backend]
    return shutil.which(binary) is not None


class SandboxRunner:
    """Executes commands under an ``IsolationProfile`` with stealth env scrubbing."""

    def __init__(self, profile: IsolationProfile) -> None:
        self.profile = profile

    def run(
        self,
        command: Sequence[str],
        *,
        proxy_socket: str | None = None,
        workdir: str | None = None,
        timeout: int | None = None,
        source_env: Mapping[str, str] | None = None,
    ) -> SandboxExecResult:
        """Build and run the isolated command, returning stdout/stderr/timing."""
        argv = build_sandbox_command(
            self.profile,
            command,
            proxy_socket=proxy_socket,
            workdir=workdir,
        )
        env = scrub_environment(source_env, self.profile, proxy_socket=proxy_socket)
        tells = tuple(detect_stealth_tells(env))
        effective_timeout = self.profile.timeout_seconds if timeout is None else timeout
        t0 = time.monotonic()
        completed = subprocess.run(
            argv,
            cwd=workdir if self.profile.backend is SandboxBackend.SUBPROCESS else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=effective_timeout,
            check=False,
        )
        dt = time.monotonic() - t0
        return SandboxExecResult(
            argv=tuple(argv),
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_seconds=dt,
            backend=self.profile.backend,
            stealth_tells_found=tells,
        )
