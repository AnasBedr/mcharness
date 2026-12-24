"""Tests for mcharness.judgemaxxing (arm registry, runbook existence, sbatch, execution)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from mcharness.config import DatasetTier, NetworkPolicy, SandboxBackend
from mcharness.judgemaxxing import (
    JUDGEMAXXING_ARMS,
    build_arm_command,
    build_arm_profile,
    build_control_arena_setting,
    dataset_tier_for_source,
    get_arm_spec,
    render_orcd_sbatch,
    run_arm_isolated,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_registered_arms_have_existing_runbooks() -> None:
    expected_arms = {
        "stage1-leak-test",
        "stage1-bridge",
        "stage1-arm-a",
        "stage2-arm-b",
        "stage2-arm-c",
        "stage2-h6",
        "track2b-swarms",
        "stage3-arm-d",
        "stage3-arm-e",
        "h7-explorations",
    }
    assert set(JUDGEMAXXING_ARMS) == expected_arms
    for arm_id, spec in JUDGEMAXXING_ARMS.items():
        doc_file = REPO_ROOT / spec.doc_path
        assert doc_file.is_file(), f"Missing runbook for {arm_id}: {doc_file}"
        gif_name = f"{doc_file.stem}.gif"
        gif_file = REPO_ROOT / "assets" / "arms" / gif_name
        assert gif_file.is_file() and gif_file.stat().st_size > 1000, f"Missing GIF: {gif_file}"
        assert f"../../assets/arms/{gif_name}" in doc_file.read_text(encoding="utf-8")
        assert spec.doc_url.endswith(spec.doc_path)
        assert spec.to_dict()["arm_id"] == arm_id

    with pytest.raises(KeyError, match="Unknown judgemaxxing arm"):
        get_arm_spec("nonexistent-arm")


def test_dataset_tier_mapping() -> None:
    assert dataset_tier_for_source("synthetic") is DatasetTier.SYNTHETIC
    assert dataset_tier_for_source("synthetic_mimic") is DatasetTier.SYNTHETIC
    assert dataset_tier_for_source("eicu") is DatasetTier.OPEN_ACCESS
    assert dataset_tier_for_source("mimic_iv") is DatasetTier.CREDENTIALED
    assert dataset_tier_for_source("insilico") is DatasetTier.CREDENTIALED
    with pytest.raises(ValueError, match="Unrecognized dataset source"):
        dataset_tier_for_source("unknown_db")


def test_build_arm_profile_enforces_h6_and_mimic_rules() -> None:
    # Non-H6 arms forbid remote APIs even on open-access eICU Demo.
    with pytest.raises(ValueError, match="does not permit remote API"):
        build_arm_profile("stage1-arm-a", source="eicu", allow_remote_api=True)

    # H6 forbids remote APIs on credentialed MIMIC-IV.
    with pytest.raises(ValueError, match="Credentialed"):
        build_arm_profile(
            "stage2-h6",
            source="mimic_iv",
            allow_remote_api=True,
            allowed_hosts=("api.openai.com",),
        )

    # H6 allows allowlisted remote API on open-access eICU Demo.
    h6 = build_arm_profile(
        "stage2-h6",
        source="eicu",
        backend=SandboxBackend.DOCKER,
        container_image="ghcr.io/criticaldata/jm:latest",
        allow_remote_api=True,
        allowed_hosts=("api.openai.com",),
    )
    assert h6.network_policy is NetworkPolicy.ALLOWLIST
    assert h6.allow_remote_patient_data is True

    # Docker backend never copies an ORCD .sif path as its Docker image.
    h6_dk_default = build_arm_profile(
        "stage2-h6",
        source="eicu",
        backend=SandboxBackend.DOCKER,
        allow_remote_api=True,
        allowed_hosts=("api.openai.com",),
    )
    assert h6_dk_default.container_image is not None
    assert not h6_dk_default.container_image.endswith(".sif")

    # Reject incompatible container image override when vLLM >= 0.37 is required.
    with pytest.raises(ValueError, match="provides vLLM 0.10"):
        build_arm_profile(
            "stage3-arm-d",
            source="mimic_iv",
            container_image="/orcd/pool/006/lceli_shared/models/gpu-arms/vllm-0.10.2.sif",
            required_vllm_version=(0, 37),
        )

    # Command & ControlArena setting check.
    cmd = build_arm_command("stage3-arm-e", source="synthetic", extra_args=["--seed", "7"])
    assert cmd[:4] == [
        "python3",
        "-m",
        "experiments.stage3_observer.run_arm_e_observer",
        "--source",
    ]
    assert cmd[-2:] == ["--seed", "7"]

    setting = build_control_arena_setting("stage3-arm-e", profile=h6)
    assert setting.setting_name == "clinical_continual_referees/stage3-arm-e"


def test_render_orcd_sbatch_and_run_arm_isolated() -> None:
    script = render_orcd_sbatch("stage1-arm-a", source="mimic_iv", gres="gpu:h100:1")
    assert "#SBATCH --gres=gpu:h100:1" in script
    assert "apptainer exec --containall --cleanenv --net --network=none --nv" in script
    assert "judgemaxxing stage1-stream --source mimic_iv" in script
    assert "PROMETHEUS_MULTIPROC_DIR" in script
    assert "cheat-sheet-computing-mit-resources.md" in script

    # Credentialed datasets forbid unisolated SUBPROCESS execution.
    with pytest.raises(PermissionError, match="SUBPROCESS"):
        run_arm_isolated(
            "stage1-arm-a",
            source="mimic_iv",
            backend=SandboxBackend.SUBPROCESS,
        )

    res = run_arm_isolated(
        "stage1-leak-test",
        source="synthetic",
        backend=SandboxBackend.SUBPROCESS,
        command_override=[sys.executable, "-c", "print('isolated-ok')"],
    )
    assert res.ok is True and res.stdout.strip() == "isolated-ok"
