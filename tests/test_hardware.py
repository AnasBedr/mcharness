"""Tests for mcharness.hardware (lab fleet registry, DUA/Blackwell/vLLM guards)."""

from __future__ import annotations

import pytest

from mcharness.config import DatasetTier, SandboxBackend
from mcharness.hardware import (
    HARDWARE_FLEET,
    LEGACY_ORCD_VLLM_SIF,
    MODERN_ORCD_VLLM_SIF,
    ORCD_PREEMPTABLE_EXCLUDE,
    HardwareProfile,
    get_hardware_profile,
    parse_vllm_version_from_image,
    select_hardware_for_arm,
    validate_hardware_for_run,
)
from mcharness.judgemaxxing import JUDGEMAXXING_ARMS, render_orcd_sbatch, resolve_arm_hardware


def test_hardware_profile_validation_errors() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        HardwareProfile(
            profile_id=" ",
            platform="local_mac",
            backend=SandboxBackend.SUBPROCESS,
            gpu_sku="MPS",
            gpu_count=1,
            vram_gb_per_gpu=32,
            cpus=8,
            mem_gb=32,
            cuda_arch="mps",
            allows_credentialed_data=True,
        )
    with pytest.raises(ValueError, match="non-negative"):
        HardwareProfile(
            profile_id="neg",
            platform="local_mac",
            backend=SandboxBackend.SUBPROCESS,
            gpu_sku="MPS",
            gpu_count=-1,
            vram_gb_per_gpu=32,
            cpus=8,
            mem_gb=32,
            cuda_arch="mps",
            allows_credentialed_data=True,
        )
    with pytest.raises(ValueError, match="positive"):
        HardwareProfile(
            profile_id="zero-cpu",
            platform="local_mac",
            backend=SandboxBackend.SUBPROCESS,
            gpu_sku="MPS",
            gpu_count=0,
            vram_gb_per_gpu=0,
            cpus=0,
            mem_gb=32,
            cuda_arch="none",
            allows_credentialed_data=True,
        )
    with pytest.raises(ValueError, match="SLURM partition"):
        HardwareProfile(
            profile_id="no-part",
            platform="mit_orcd",
            backend=SandboxBackend.APPTAINER,
            gpu_sku="L40S",
            gpu_count=1,
            vram_gb_per_gpu=48,
            cpus=6,
            mem_gb=48,
            cuda_arch="sm_89",
            allows_credentialed_data=True,
        )
    with pytest.raises(ValueError, match="Modal cloud overflow"):
        HardwareProfile(
            profile_id="bad-modal",
            platform="modal_cloud",
            backend=SandboxBackend.DOCKER,
            gpu_sku="H100",
            gpu_count=1,
            vram_gb_per_gpu=80,
            cpus=8,
            mem_gb=64,
            cuda_arch="sm_90",
            allows_credentialed_data=True,
        )


def test_hardware_lookup_and_vllm_version_parser() -> None:
    for pid, hw in HARDWARE_FLEET.items():
        assert get_hardware_profile(pid) is hw
        assert hw.to_dict()["total_vram_gb"] == hw.total_vram_gb
    with pytest.raises(KeyError, match="Unknown hardware profile"):
        get_hardware_profile("unknown-gpu-box")

    assert parse_vllm_version_from_image(LEGACY_ORCD_VLLM_SIF) == (0, 10)
    assert parse_vllm_version_from_image(MODERN_ORCD_VLLM_SIF) == (0, 37)
    assert parse_vllm_version_from_image("modal://vllm-0.28.0") == (0, 28)
    assert parse_vllm_version_from_image("ubuntu:24.04") is None
    assert parse_vllm_version_from_image(None) is None


def test_validate_hardware_guards_dua_blackwell_vllm_and_vram() -> None:
    modal = get_hardware_profile("modal-overflow")
    with pytest.raises(PermissionError, match="CREDENTIALED"):
        validate_hardware_for_run(modal, dataset_tier=DatasetTier.CREDENTIALED)
    validate_hardware_for_run(modal, dataset_tier=DatasetTier.OPEN_ACCESS)

    b200 = get_hardware_profile("orcd-b200-1")
    with pytest.raises(ValueError, match="PyTorch 2.6"):
        validate_hardware_for_run(
            b200, dataset_tier=DatasetTier.CREDENTIALED, torch_version=(2, 6)
        )
    validate_hardware_for_run(
        b200, dataset_tier=DatasetTier.CREDENTIALED, torch_version=(2, 11)
    )

    l40s = get_hardware_profile("orcd-l40s-1")
    with pytest.raises(ValueError, match="below required 140 GB"):
        validate_hardware_for_run(l40s, dataset_tier=DatasetTier.OPEN_ACCESS, min_vram_gb=140)
    with pytest.raises(ValueError, match="provides vLLM 0.10"):
        validate_hardware_for_run(
            l40s, dataset_tier=DatasetTier.OPEN_ACCESS, required_vllm_version=(0, 37)
        )


def test_select_hardware_and_arm_routing() -> None:
    # Every registered arm resolves to a valid hardware profile on both eICU and MIMIC-IV.
    for arm_id in JUDGEMAXXING_ARMS:
        hw_eicu = resolve_arm_hardware(arm_id, source="eicu")
        hw_mimic = resolve_arm_hardware(arm_id, source="mimic_iv")
        assert hw_mimic.allows_credentialed_data is True
        assert hw_eicu.profile_id in HARDWARE_FLEET

    # Gate 0 defaults to CPU-only ORCD node (saves GPU QOS).
    gate0_sbatch = render_orcd_sbatch("stage1-leak-test", source="mimic_iv")
    assert "#SBATCH --partition=mit_normal\n" in gate0_sbatch
    assert "--gres=" not in gate0_sbatch
    assert " --nv " not in gate0_sbatch

    # Arm C defaults to 3x L40S matching judgemaxxing/scripts/orcd_arm_c_committees_eicu.sbatch.
    arm_c_sbatch = render_orcd_sbatch("stage2-arm-c", source="eicu")
    assert "#SBATCH --gres=gpu:l40s:3" in arm_c_sbatch
    assert "#SBATCH --cpus-per-task=12" in arm_c_sbatch
    assert "#SBATCH --mem=96G" in arm_c_sbatch

    # Preemptable fallback picks mit_preemptable + excludes bad nodes from TabularJEPA.
    arm_a_pre = render_orcd_sbatch("stage1-arm-a", source="mimic_iv", prefer_preemptable=True)
    assert "#SBATCH --partition=mit_preemptable" in arm_a_pre
    assert f"#SBATCH --exclude={','.join(ORCD_PREEMPTABLE_EXCLUDE)}" in arm_a_pre

    # Override to non-SLURM host fails closed on render_orcd_sbatch.
    with pytest.raises(ValueError, match="not a MIT ORCD SLURM target"):
        render_orcd_sbatch("stage1-arm-a", source="eicu", hardware="brev-h100-1")

    # Override to legacy .sif with required_vllm_version=(0, 37) fails closed.
    with pytest.raises(ValueError, match="provides vLLM 0.10"):
        render_orcd_sbatch(
            "stage3-arm-d",
            source="mimic_iv",
            vllm_sif=LEGACY_ORCD_VLLM_SIF,
            required_vllm_version=(0, 37),
        )

    # Unsatisfiable VRAM constraint raises clearly.
    with pytest.raises(ValueError, match="No compatible hardware profile"):
        select_hardware_for_arm(
            "orcd-l40s-1", ("orcd-a100-1",), dataset_tier=DatasetTier.OPEN_ACCESS, min_vram_gb=500
        )
