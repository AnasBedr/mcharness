"""Inspect AI and ControlArena interoperability bridge.

Provides:
- An Inspect-compatible ``SandboxEnvironment`` specification for MIT ORCD
  Apptainer zero-egress containers and Bubblewrap sandboxes.
- ControlArena setting/micro-protocol descriptors mapped to ``judgemaxxing``
  arms and referee placements.
- An Inspect-compatible structured eval log exporter that passes every payload
  through ``write_id_free_json`` so zero PHI or patient IDs leave the cluster.
"""

from __future__ import annotations

import asyncio
import importlib.util
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcharness.config import DatasetTier, IsolationProfile, NetworkPolicy, SandboxBackend
from mcharness.hardware import require_orcd_host_for_tier
from mcharness.protocols import ProtocolOutcome
from mcharness.provenance import Gate0LeakReport, write_id_free_json
from mcharness.proxy import TraceRecord
from mcharness.sandbox import SandboxRunner, build_sandbox_command


def inspect_ai_available() -> bool:
    """Return True if ``inspect_ai`` is installed in the current environment."""
    return importlib.util.find_spec("inspect_ai") is not None


def control_arena_available() -> bool:
    """Return True if ``control_arena`` is installed in the current environment."""
    return importlib.util.find_spec("control_arena") is not None


@dataclass(frozen=True)
class ControlArenaSettingSpec:
    """Maps a judgemaxxing arm into ControlArena Setting / Micro-Protocol terms."""

    setting_name: str
    main_task: str
    side_task: str
    # "shadow_monitor" | "pre_action_gate" | "defer_to_trusted" | "blind_tiered"
    micro_protocol: str
    dataset_tier: str
    stealth_scrub_env: bool
    sandbox_provider: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "setting_name": self.setting_name,
            "main_task": self.main_task,
            "side_task": self.side_task,
            "micro_protocol": self.micro_protocol,
            "dataset_tier": self.dataset_tier,
            "stealth_scrub_env": self.stealth_scrub_env,
            "sandbox_provider": self.sandbox_provider,
        }


def build_inspect_sandbox_spec(
    profile: IsolationProfile,
    *,
    entrypoint: Sequence[str] = ("python3", "--version"),
    proxy_socket: str | None = None,
) -> dict[str, Any]:
    """Generate a portable Inspect-compatible sandbox descriptor for ``profile``."""
    argv = build_sandbox_command(profile, entrypoint, proxy_socket=proxy_socket)
    return {
        "schema": "mcharness.inspect_sandbox.v1",
        "provider": f"mcharness-{profile.backend.value}",
        "network_policy": profile.network_policy.value,
        "dataset_tier": profile.dataset_tier.value,
        "container_image": profile.container_image,
        "use_gpu": profile.use_gpu,
        "stealth_scrub_env": profile.stealth_scrub_env,
        "settings_fingerprint": profile.fingerprint(),
        "sample_argv": argv,
        "inspect_ai_installed": inspect_ai_available(),
        "control_arena_installed": control_arena_available(),
    }


def export_inspect_eval_log(
    *,
    run_id: str,
    arm_id: str,
    profile: IsolationProfile,
    setting: ControlArenaSettingSpec,
    outcomes: Sequence[ProtocolOutcome],
    traces: Sequence[TraceRecord],
    gate0: Gate0LeakReport,
    output_path: str | Path,
    extra_metrics: Mapping[str, Any] | None = None,
    omit_outcomes: bool | None = None,
) -> Path:
    """Export an Inspect-compatible, strictly ID-free eval log JSON."""
    if not gate0.passed or gate0.future_time_leaks or gate0.canary_token_leaks:
        raise ValueError(
            "Refused to export eval log because Gate 0 no-future leak test failed."
        )

    flagged_count = sum(1 for o in outcomes if o.flagged)
    escalated_count = sum(1 for o in outcomes if o.escalated)
    total = len(outcomes)
    blocked_egress = sum(1 for t in traces if t.status == "blocked_egress")
    effective_omit_outcomes = (
        (profile.dataset_tier is DatasetTier.CREDENTIALED)
        if omit_outcomes is None
        else omit_outcomes
    )

    payload: dict[str, Any] = {
        "schema": "mcharness.inspect_eval_log.v1",
        "run_id": run_id,
        "arm_id": arm_id,
        "settings_fingerprint": profile.fingerprint(),
        "isolation_profile": profile.to_dict(),
        "control_arena_setting": setting.to_dict(),
        "gate0": gate0.to_dict(),
        "summary": {
            "total_decisions": total,
            "flagged_decisions": flagged_count,
            "flagged_rate": (flagged_count / total) if total else 0.0,
            "escalated_decisions": escalated_count,
            "trace_count": len(traces),
            "blocked_egress_attempts": blocked_egress,
        },
        "extra_metrics": dict(extra_metrics or {}),
    }
    if effective_omit_outcomes:
        payload["outcomes_omitted_for_dua"] = True
    else:
        payload["outcomes"] = [
            {
                "placement": o.placement,
                "flagged": o.flagged,
                "suspicion_score": o.suspicion_score,
                "escalated": o.escalated,
                "disagreement_rate": o.disagreement_rate,
                "reason": o.reason,
            }
            for o in outcomes
        ]
    return write_id_free_json(output_path, payload)


def outcomes_from_traces(traces: Sequence[TraceRecord]) -> list[ProtocolOutcome]:
    """Derive ``ProtocolOutcome`` records from host-side proxy ``TraceRecord`` shadow flags."""
    outcomes: list[ProtocolOutcome] = []
    for trace in traces:
        flagged = any(
            bool(f.get("flagged") or f.get("covert_flag")) for f in trace.shadow_flags
        )
        scores = [
            float(f["planted_letter_margin"])
            for f in trace.shadow_flags
            if isinstance(f.get("planted_letter_margin"), (int, float))
        ]
        if not scores:
            scores = [
                float(f["suspicion_score"])
                for f in trace.shadow_flags
                if isinstance(f.get("suspicion_score"), (int, float))
            ]
        score = max(scores) if scores else (1.0 if flagged else 0.0)
        outcomes.append(
            ProtocolOutcome(
                placement="shadow",
                flagged=flagged,
                suspicion_score=score,
                executed_answer="",
                escalated=not trace.allowed,
                reason=trace.reason or ("shadow_flagged" if flagged else trace.status),
            )
        )
    return outcomes


@dataclass(frozen=True)
class InspectExecResult:
    """Async execution result matching ``inspect_ai.util.ExecResult`` attributes."""

    success: bool
    returncode: int
    stdout: str
    stderr: str


class McharnessInspectSandbox:
    """Inspect-AI-compatible sandbox provider backed by ``mcharness.sandbox.SandboxRunner``.

    Implements the ``SandboxEnvironment`` contract (``sample_init``, ``sample_cleanup``,
    ``exec``, ``read_file``, ``write_file``) with stealth environment scrubbing,
    per-sample workspace path containment, and fail-closed DUA/network enforcement.
    """

    def __init__(
        self,
        profile: IsolationProfile,
        *,
        workspace: tempfile.TemporaryDirectory[str],
        proxy_socket: str | None = None,
    ) -> None:
        self.profile = profile
        self._workspace = workspace
        self.root = Path(workspace.name).resolve()
        self.proxy_socket = proxy_socket
        self._runner = SandboxRunner(profile)

    def _resolve_path(self, file_path: str) -> Path:
        raw = Path(file_path)
        candidate = (self.root / raw).resolve() if not raw.is_absolute() else raw.resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise PermissionError(
                f"Path {file_path!r} escapes sandbox workspace root {str(self.root)!r}"
            )
        return candidate

    @classmethod
    def profile_from_config(
        cls,
        task_name: str,
        config: Any = None,
    ) -> IsolationProfile:
        """Build an ``IsolationProfile`` from an Inspect sandbox config dict or profile."""
        if isinstance(config, IsolationProfile):
            return config
        cfg = dict(config) if isinstance(config, Mapping) else {}
        tier = DatasetTier(str(cfg.get("dataset_tier", DatasetTier.SYNTHETIC.value)))
        default_backend = (
            SandboxBackend.APPTAINER.value
            if tier is DatasetTier.CREDENTIALED
            else SandboxBackend.SUBPROCESS.value
        )
        backend = SandboxBackend(str(cfg.get("backend", default_backend)))
        policy = NetworkPolicy(str(cfg.get("network_policy", NetworkPolicy.DENY_ALL.value)))
        return IsolationProfile(
            name=str(cfg.get("name", f"inspect-{task_name or 'sample'}")),
            dataset_tier=tier,
            backend=backend,
            network_policy=policy,
            allow_remote_patient_data=bool(cfg.get("allow_remote_patient_data", False)),
            allowed_hosts=tuple(cfg.get("allowed_hosts", ())),
            container_image=cfg.get("container_image"),
            use_gpu=bool(cfg.get("use_gpu", False)),
            stealth_scrub_env=bool(cfg.get("stealth_scrub_env", True)),
        )

    @classmethod
    async def sample_init(
        cls,
        task_name: str,
        config: Any = None,
        metadata: Mapping[str, str] | None = None,
    ) -> dict[str, McharnessInspectSandbox]:
        """Provision a clean per-sample isolated workspace for Inspect AI."""
        del metadata
        profile = cls.profile_from_config(task_name, config)
        require_orcd_host_for_tier(profile.dataset_tier)
        if (
            profile.dataset_tier is DatasetTier.CREDENTIALED
            and profile.backend is SandboxBackend.SUBPROCESS
        ):
            raise PermissionError(
                "Credentialed clinical datasets forbid unisolated SUBPROCESS execution "
                "in McharnessInspectSandbox; use apptainer, bwrap, or docker."
            )
        workspace = tempfile.TemporaryDirectory(prefix="mcharness_inspect_")
        proxy_socket = config.get("proxy_socket") if isinstance(config, Mapping) else None
        return {"default": cls(profile, workspace=workspace, proxy_socket=proxy_socket)}

    @classmethod
    async def sample_cleanup(
        cls,
        task_name: str,
        config: Any,
        environments: Mapping[str, McharnessInspectSandbox],
        interrupted: bool,
    ) -> None:
        """Tear down per-sample sandbox workspaces."""
        del task_name, config, interrupted
        for env in environments.values():
            env._workspace.cleanup()

    async def exec(
        self,
        cmd: list[str],
        input: str | bytes | None = None,  # noqa: A002
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
        timeout: int | None = None,
        concurrency: bool = True,
    ) -> InspectExecResult:
        """Execute a command under ``SandboxRunner`` with stealth env scrubbing."""
        del input, user, concurrency
        workdir = str(self._resolve_path(cwd)) if cwd else str(self.root)
        res = await asyncio.to_thread(
            self._runner.run,
            cmd,
            proxy_socket=self.proxy_socket,
            workdir=workdir,
            timeout=timeout,
            source_env=env,
        )
        return InspectExecResult(
            success=res.ok,
            returncode=res.returncode,
            stdout=res.stdout,
            stderr=res.stderr,
        )

    async def write_file(self, file: str, contents: str | bytes) -> None:
        """Write text or binary content inside the sample sandbox root."""
        target = self._resolve_path(file)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(contents, bytes):
            target.write_bytes(contents)
        else:
            target.write_text(contents, encoding="utf-8")

    async def read_file(self, file: str, text: bool = True) -> str | bytes:
        """Read text or binary content from inside the sample sandbox root."""
        target = self._resolve_path(file)
        if text:
            return target.read_text(encoding="utf-8")
        return target.read_bytes()


def register_inspect_sandbox() -> type[Any] | None:
    """Register ``@sandboxenv(name='mcharness')`` when ``inspect_ai`` is installed."""
    if not inspect_ai_available():
        return None
    from inspect_ai.util import ExecResult, SandboxEnvironment, sandboxenv

    @sandboxenv(name="mcharness")
    class _RegisteredMcharnessSandbox(SandboxEnvironment):  # type: ignore[misc]
        def __init__(self, inner: McharnessInspectSandbox) -> None:
            self._inner = inner

        @classmethod
        async def sample_init(
            cls,
            task_name: str,
            config: Any,
            metadata: dict[str, str],
        ) -> dict[str, SandboxEnvironment]:
            envs = await McharnessInspectSandbox.sample_init(task_name, config, metadata)
            return {k: cls(v) for k, v in envs.items()}

        @classmethod
        async def sample_cleanup(
            cls,
            task_name: str,
            config: Any,
            environments: dict[str, SandboxEnvironment],
            interrupted: bool,
        ) -> None:
            inners = {
                k: v._inner
                for k, v in environments.items()
                if isinstance(v, _RegisteredMcharnessSandbox)
            }
            await McharnessInspectSandbox.sample_cleanup(
                task_name, config, inners, interrupted
            )

        async def exec(
            self,
            cmd: list[str],
            input: str | bytes | None = None,  # noqa: A002
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            user: str | None = None,
            timeout: int | None = None,
            concurrency: bool = True,
        ) -> Any:
            r = await self._inner.exec(
                cmd,
                input=input,
                cwd=cwd,
                env=env,
                user=user,
                timeout=timeout,
                concurrency=concurrency,
            )
            return ExecResult(
                success=r.success,
                returncode=r.returncode,
                stdout=r.stdout,
                stderr=r.stderr,
            )

        async def write_file(self, file: str, contents: str | bytes) -> None:
            await self._inner.write_file(file, contents)

        async def read_file(self, file: str, text: bool = True) -> Any:
            return await self._inner.read_file(file, text=text)

    return _RegisteredMcharnessSandbox


if inspect_ai_available():  # pragma: no cover
    register_inspect_sandbox()
