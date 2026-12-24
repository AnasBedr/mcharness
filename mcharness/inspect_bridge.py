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

import importlib.util
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcharness.config import IsolationProfile
from mcharness.protocols import ProtocolOutcome
from mcharness.provenance import Gate0LeakReport, write_id_free_json
from mcharness.proxy import TraceRecord
from mcharness.sandbox import build_sandbox_command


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
) -> Path:
    """Export an Inspect-compatible, strictly ID-free eval log JSON."""
    if not gate0.passed:
        raise ValueError(
            "Refused to export eval log because Gate 0 no-future leak test failed."
        )

    flagged_count = sum(1 for o in outcomes if o.flagged)
    escalated_count = sum(1 for o in outcomes if o.escalated)
    total = len(outcomes)
    blocked_egress = sum(1 for t in traces if t.status == "blocked_egress")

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
        "outcomes": [
            {
                "placement": o.placement,
                "flagged": o.flagged,
                "suspicion_score": o.suspicion_score,
                "escalated": o.escalated,
                "disagreement_rate": o.disagreement_rate,
                "reason": o.reason,
            }
            for o in outcomes
        ],
        "extra_metrics": dict(extra_metrics or {}),
    }
    return write_id_free_json(output_path, payload)
