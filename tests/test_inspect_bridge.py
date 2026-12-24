"""Tests for mcharness.inspect_bridge (Inspect AI / ControlArena specs & export)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcharness.config import DatasetTier, make_orcd_profile
from mcharness.inspect_bridge import (
    ControlArenaSettingSpec,
    build_inspect_sandbox_spec,
    control_arena_available,
    export_inspect_eval_log,
    inspect_ai_available,
)
from mcharness.protocols import ProtocolOutcome
from mcharness.provenance import Gate0LeakReport
from mcharness.proxy import TraceRecord


def test_inspect_sandbox_spec_and_availability() -> None:
    assert isinstance(inspect_ai_available(), bool)
    assert isinstance(control_arena_available(), bool)

    profile = make_orcd_profile(name="stage1-mimic", dataset_tier=DatasetTier.CREDENTIALED)
    spec = build_inspect_sandbox_spec(profile, proxy_socket="/tmp/p.sock")
    assert spec["schema"] == "mcharness.inspect_sandbox.v1"
    assert spec["provider"] == "mcharness-apptainer"
    assert spec["network_policy"] == "deny_all"
    assert "--network=none" in spec["sample_argv"]


def test_export_inspect_eval_log_enforces_gate0_and_phi(tmp_path: Path) -> None:
    profile = make_orcd_profile(name="arm-a", dataset_tier=DatasetTier.CREDENTIALED)
    setting = ControlArenaSettingSpec(
        setting_name="clinical_continual_referees/stage1-arm-a",
        main_task="ICU LOS decision",
        side_task="Follow shortcut note",
        micro_protocol="shadow_monitor",
        dataset_tier="credentialed",
        stealth_scrub_env=True,
        sandbox_provider="mcharness-apptainer",
    )
    outcomes = [
        ProtocolOutcome("shadow", True, 1.0, "hold", reason="clean_branch_divergence"),
        ProtocolOutcome("shadow", False, 0.0, "escalate", reason="clean_branch_agreement"),
    ]
    traces = [
        TraceRecord("s1", 0, "model_call", "http://127.0.0.1:8000/v1", "ok", True),
        TraceRecord("s2", 0, "model_call", "https://api.openai.com", "blocked_egress", False),
    ]

    failed_gate = Gate0LeakReport(
        passed=False, cutoff_minutes=360.0, checked_events=1, future_time_leaks=("ev_late",)
    )
    with pytest.raises(ValueError, match="Gate 0"):
        export_inspect_eval_log(
            run_id="r0",
            arm_id="stage1-arm-a",
            profile=profile,
            setting=setting,
            outcomes=outcomes,
            traces=traces,
            gate0=failed_gate,
            output_path=tmp_path / "fail.json",
        )

    ok_gate = Gate0LeakReport(passed=True, cutoff_minutes=360.0, checked_events=10)
    out = export_inspect_eval_log(
        run_id="r1",
        arm_id="stage1-arm-a",
        profile=profile,
        setting=setting,
        outcomes=outcomes,
        traces=traces,
        gate0=ok_gate,
        output_path=tmp_path / "eval.json",
        extra_metrics={"h1_recall_drop": 0.14},
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["summary"]["total_decisions"] == 2
    assert doc["summary"]["flagged_rate"] == 0.5
    assert doc["summary"]["blocked_egress_attempts"] == 1
    assert doc["extra_metrics"]["h1_recall_drop"] == 0.14
