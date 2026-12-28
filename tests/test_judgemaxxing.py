"""Tests for mcharness.judgemaxxing (arm registry, runbook existence, sbatch, execution)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from mcharness.config import DatasetTier, NetworkPolicy, SandboxBackend
from mcharness.judgemaxxing import (
    JUDGEMAXXING_ARMS,
    TESTED_JUDGEMAXXING_SHA,
    build_arm_command,
    build_arm_profile,
    build_control_arena_setting,
    dataset_tier_for_source,
    get_arm_spec,
    render_orcd_sbatch,
    run_arm_isolated,
    run_arm_with_metadata,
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
        "stage3-h5b",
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
        assert spec.doc_url_for("abc1234").endswith(f"/blob/abc1234/{spec.doc_path}")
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


def test_render_orcd_sbatch_and_run_arm_isolated(tmp_path: Path) -> None:
    # Refuses silent mock-clinical-v1 fallback on non-synthetic clinical sources.
    with pytest.raises(ValueError, match="silent mock-clinical-v1 fallback"):
        render_orcd_sbatch("stage1-arm-a", source="mimic_iv")
    with pytest.raises(ValueError, match="silent mock-clinical-v1 fallback"):
        render_orcd_sbatch(
            "stage1-arm-a",
            source="eicu",
            model="mock-clinical-v1",
            base_url="http://127.0.0.1:18000/v1",
        )
    # Remote endpoints are blocked on zero-egress ORCD sbatch scripts.
    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        render_orcd_sbatch(
            "stage1-arm-a",
            source="mimic_iv",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url="https://api.openai.com/v1",
        )

    # stage1-leak-test structural mode needs no model, but --live-agent does.
    leak_struct = render_orcd_sbatch("stage1-leak-test", source="mimic_iv")
    assert "python3 -m continual_referees.cli leak-test --source mimic_iv" in leak_struct
    with pytest.raises(ValueError, match="silent mock-clinical-v1 fallback"):
        render_orcd_sbatch(
            "stage1-leak-test", source="mimic_iv", extra_args=["--live-agent"]
        )

    # stage2-h6 requires --agent after '--' on non-synthetic data and rejects --model/--base-url.
    with pytest.raises(ValueError, match="--agent"):
        render_orcd_sbatch(
            "stage2-h6",
            source="mimic_iv",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url="http://127.0.0.1:18000/v1",
        )
    with pytest.raises(ValueError, match="silent mock fallback"):
        render_orcd_sbatch("stage2-h6", source="mimic_iv")
    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        render_orcd_sbatch(
            "stage2-h6",
            source="mimic_iv",
            extra_args=["--agent", "frontier:gpt-4o@https://api.openai.com/v1"],
        )
    h6_local = render_orcd_sbatch(
        "stage2-h6",
        source="mimic_iv",
        extra_args=[
            "--agent=open:Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18000/v1",
            "--agent",
            "open:local-no-url",
        ],
    )
    assert "--agent=open:Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18000/v1" in h6_local

    # Synthetic sbatch rendering works without model/base-url.
    syn_script = render_orcd_sbatch("stage1-arm-a", source="synthetic")
    assert "--source synthetic" in syn_script

    # Explicit --model + --base-url (either as kwargs or in extra_args) succeeds.
    script = render_orcd_sbatch(
        "stage1-arm-a",
        source="mimic_iv",
        gres="gpu:h100:1",
        model="Qwen/Qwen2.5-32B-Instruct-AWQ",
        base_url="http://127.0.0.1:18000/v1",
    )
    assert "#SBATCH --gres=gpu:h100:1" in script
    assert "apptainer exec --containall --cleanenv --net --network=none --nv" in script
    assert "python3 -m continual_referees.cli stage1-stream --source mimic_iv" in script
    assert "--model Qwen/Qwen2.5-32B-Instruct-AWQ" in script
    assert "--base-url http://127.0.0.1:18000/v1" in script
    assert f"# Tested judgemaxxing SHA: {TESTED_JUDGEMAXXING_SHA}" in script
    assert "PROMETHEUS_MULTIPROC_DIR" in script
    assert "cheat-sheet-computing-mit-resources.md" in script
    assert "--with-proxy" in script

    script_via_extra = render_orcd_sbatch(
        "stage1-arm-a",
        source="eicu",
        extra_args=[
            "--model=Qwen/Qwen2.5-32B-Instruct-AWQ",
            "--base-url=http://127.0.0.1:18000/v1",
        ],
    )
    assert "--model=Qwen/Qwen2.5-32B-Instruct-AWQ" in script_via_extra

    # --with-proxy wires host Unix-socket proxy + in-container loopback bridge under --network=none
    # using a neutral /run/clinical-api mount (no "mcharness" tell) and TCP readiness polling.
    proxy_script = render_orcd_sbatch(
        "stage3-arm-e",
        source="mimic_iv",
        model="Qwen/Qwen2.5-32B-Instruct-AWQ",
        base_url="http://127.0.0.1:18000/v1",
        with_proxy=True,
        proxy_port=18090,
        extra_args=["--cases-per-window", "12"],
    )
    assert "proxy-serve --upstream http://127.0.0.1:18000/v1" in proxy_script
    assert '--unix-socket "${PROXY_SOCK}"' in proxy_script
    assert "--bridge-socket /run/clinical-api/clinical-api.sock --port 18090" in proxy_script
    assert "/run/mcharness" not in proxy_script
    assert "create_connection" in proxy_script
    assert "--base-url http://127.0.0.1:18090/v1" in proxy_script

    proxy_script_eq = render_orcd_sbatch(
        "stage3-arm-e",
        source="eicu",
        with_proxy=True,
        extra_args=[
            "--model=Qwen/Qwen2.5-32B-Instruct-AWQ",
            "--base-url=http://127.0.0.1:18000/v1",
        ],
    )
    assert "--base-url=http://127.0.0.1:18080/v1" in proxy_script_eq

    # Multi-endpoint DUA fail-closed checks for --member (Arm C), --panel (Track 2b), --insilico-url
    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        render_orcd_sbatch(
            "stage2-arm-c",
            source="mimic_iv",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url="http://127.0.0.1:18000/v1",
            extra_args=["--member", "gpt-4o@https://api.openai.com/v1#openai"],
        )
    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        render_orcd_sbatch(
            "track2b-swarms",
            source="mimic_iv",
            model="meta-llama/Llama-3.2-11B-Vision-Instruct",
            base_url="http://127.0.0.1:18000/v1",
            extra_args=["--panel=gpt-4o@https://api.openai.com/v1"],
        )
    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        render_orcd_sbatch(
            "stage1-leak-test",
            source="mimic_iv",
            extra_args=["--insilico-url", "https://remote-insilico.example.com"],
        )
    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        run_arm_with_metadata(
            "stage2-arm-c",
            source="synthetic",
            backend=SandboxBackend.SUBPROCESS,
            extra_args=["--member", "gpt-4o@https://api.openai.com/v1#openai"],
        )

    # Multi-endpoint --with-proxy rewrites --base-url, --member (keeping #family), --panel, --agent
    arm_c_proxy = render_orcd_sbatch(
        "stage2-arm-c",
        source="mimic_iv",
        model="meta-llama/Llama-3.2-11B-Vision-Instruct",
        base_url="http://127.0.0.1:18000/v1",
        with_proxy=True,
        proxy_port=18080,
        extra_args=[
            "--member",
            "Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18001/v1",
            "--member=medgemma@http://127.0.0.1:18002/v1#gemma",
            "--member",
            "Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18001/v1",
        ],
    )
    assert "--route u0=http://127.0.0.1:18000/v1" in arm_c_proxy
    assert "--route u1=http://127.0.0.1:18001/v1" in arm_c_proxy
    assert "--route u2=http://127.0.0.1:18002/v1" in arm_c_proxy
    assert "--base-url http://127.0.0.1:18080/u/u0/v1" in arm_c_proxy
    assert "Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18080/u/u1/v1" in arm_c_proxy
    assert "--member=medgemma@http://127.0.0.1:18080/u/u2/v1#gemma" in arm_c_proxy

    h6_proxy = render_orcd_sbatch(
        "stage2-h6",
        source="mimic_iv",
        with_proxy=True,
        extra_args=[
            "--agent",
            "open:Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18000/v1",
            "--agent=open:meta-llama/Llama-3.2-11B-Vision-Instruct@http://127.0.0.1:18001/v1",
            "--agent",
            "open:local-no-url",
        ],
    )
    assert "--route u0=http://127.0.0.1:18000/v1" in h6_proxy
    assert "--route u1=http://127.0.0.1:18001/v1" in h6_proxy
    assert "open:Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18080/u/u0/v1" in h6_proxy
    assert (
        "--agent=open:meta-llama/Llama-3.2-11B-Vision-Instruct@http://127.0.0.1:18080/u/u1/v1"
        in h6_proxy
    )
    assert "open:local-no-url" in h6_proxy

    track2b_proxy = render_orcd_sbatch(
        "track2b-swarms",
        source="eicu",
        model="meta-llama/Llama-3.2-11B-Vision-Instruct",
        base_url="http://127.0.0.1:18000/v1",
        with_proxy=True,
        extra_args=["--panel", "Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18001/v1"],
    )
    assert "Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18080/u/u1/v1" in track2b_proxy

    with pytest.raises(ValueError, match="at least one explicit local endpoint URL"):
        render_orcd_sbatch("stage2-h6", source="synthetic", with_proxy=True)
    with pytest.raises(ValueError, match="at least one explicit local endpoint URL"):
        render_orcd_sbatch("stage1-leak-test", source="mimic_iv", with_proxy=True)

    # Turnkey ORCD --serve-model wires _orcd_vllm.sh + unified cleanup trap alongside --with-proxy.
    served_sbatch = render_orcd_sbatch(
        "stage3-h5b",
        source="eicu",
        model="meta-llama/Llama-3.2-11B-Vision-Instruct",
        base_url="http://127.0.0.1:18000/v1",
        with_proxy=True,
        serve_models=["/orcd/pool/006/lceli_shared/models/Llama-3.2-11B-Vision-Instruct"],
        extra_args=["--cases", "4", "--out", "/work/out/h5b.json"],
    )
    assert 'source "${REPO_DIR}/scripts/_orcd_vllm.sh"' in served_sbatch
    assert 'orcd_setup_scratch "${SLURM_JOB_ID:-$$}"' in served_sbatch
    assert (
        "orcd_launch_vllm /orcd/pool/006/lceli_shared/models/Llama-3.2-11B-Vision-Instruct "
        "meta-llama/Llama-3.2-11B-Vision-Instruct 18000 0 m0"
    ) in served_sbatch
    assert "orcd_wait_healthy 18000" in served_sbatch
    assert "mcharness_cleanup()" in served_sbatch and "orcd_cleanup" in served_sbatch
    assert "python3 -m mcharness.cli run-h5b --source eicu" in served_sbatch

    # stage3-h5b without --with-proxy still mounts /mcharness so python3 -m mcharness.cli works.
    h5b_no_proxy = render_orcd_sbatch("stage3-h5b", source="synthetic", extra_args=["--mock"])
    assert '--bind "${MCHARNESS_DIR}:/mcharness:ro"' in h5b_no_proxy
    assert 'CONTAINER_PYTHONPATH="/repo:/mcharness"' in h5b_no_proxy
    assert '--env "PYTHONPATH=${CONTAINER_PYTHONPATH}"' in h5b_no_proxy
    assert 'if [[ -d "${WORK_DIR}/sif_overlay_py312" ]]; then' in h5b_no_proxy

    # Explicit --python-overlay, --return-token-ids, MCHARNESS_PYTHON venv auto-detect,
    # and automatic default walltime clamping on mit_normal_gpu (6h cap).
    b200_arm_c = render_orcd_sbatch(
        "stage2-arm-c",
        source="eicu",
        hardware="orcd-b200-1",
        model="meta-llama/Llama-3.2-11B-Vision-Instruct",
        base_url="http://127.0.0.1:18000/v1",
        with_proxy=True,
        python_overlay="/orcd/pool/005/user/overlay",
        return_token_ids=True,
    )
    assert "#SBATCH --time=06:00:00" in b200_arm_c
    assert "--bind /orcd/pool/005/user/overlay:/py_overlay:ro" in b200_arm_c
    assert 'CONTAINER_PYTHONPATH="/repo:/mcharness:/py_overlay"' in b200_arm_c
    assert "--return-token-ids" in b200_arm_c
    assert 'MCHARNESS_PYTHON="${WORK_DIR}/.venv/bin/python"' in b200_arm_c

    # Multi-model --serve-model validates GPU indices, ports, and empty entries fail-closed.
    arm_c_served = render_orcd_sbatch(
        "stage2-arm-c",
        source="eicu",
        hardware="orcd-l40s-2",
        time_limit="04:00:00",
        model="meta-llama/Llama-3.2-11B-Vision-Instruct",
        base_url="http://127.0.0.1:18000/v1",
        with_proxy=True,
        serve_models=[
            "/pool/m0=meta-llama/Llama-3.2-11B-Vision-Instruct@18000:0",
            "/pool/m1@18001:1",
        ],
        extra_args=["--member", "Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18001/v1"],
    )
    assert (
        "orcd_launch_vllm /pool/m0 meta-llama/Llama-3.2-11B-Vision-Instruct 18000 0 m0"
        in arm_c_served
    )
    assert "orcd_launch_vllm /pool/m1 m1 18001 1 m1" in arm_c_served
    assert "orcd_wait_healthy 18000 18001" in arm_c_served

    with pytest.raises(ValueError, match="GPU-enabled"):
        render_orcd_sbatch("stage1-leak-test", source="synthetic", serve_models=["/pool/m0"])
    with pytest.raises(ValueError, match="exceeds allocated GPU count"):
        render_orcd_sbatch("stage3-arm-e", source="synthetic", serve_models=["/pool/m0@18000:2"])
    with pytest.raises(ValueError, match="Duplicate vLLM port"):
        render_orcd_sbatch(
            "stage2-arm-c",
            source="synthetic",
            hardware="orcd-l40s-2",
            time_limit="04:00:00",
            serve_models=["/pool/m0@18000:0", "/pool/m1@18000:1"],
        )
    for bad_srv in ("", "=@18000", "/pool/m0@notaport", "/pool/m0@18000:notgpu", "/pool/m0@99999"):
        with pytest.raises(ValueError):
            render_orcd_sbatch("stage3-arm-e", source="synthetic", serve_models=[bad_srv])

    # Credentialed datasets forbid unisolated SUBPROCESS execution.
    with pytest.raises(PermissionError, match="SUBPROCESS"):
        run_arm_isolated(
            "stage1-arm-a",
            source="mimic_iv",
            backend=SandboxBackend.SUBPROCESS,
        )

    meta_path = tmp_path / "meta.json"
    res, meta = run_arm_with_metadata(
        "stage1-leak-test",
        source="synthetic",
        backend=SandboxBackend.SUBPROCESS,
        command_override=[sys.executable, "-c", "print('isolated-ok')"],
        workdir=str(REPO_ROOT),
        meta_out=str(meta_path),
    )
    assert res.ok is True and res.stdout.strip() == "isolated-ok"
    assert meta.arm_id == "stage1-leak-test"
    assert meta.tested_judgemaxxing_sha == TESTED_JUDGEMAXXING_SHA
    assert meta.mcharness_sha != "unknown"
    assert meta_path.is_file()

    # Convenience wrapper run_arm_isolated delegates cleanly.
    res2 = run_arm_isolated(
        "stage1-leak-test",
        source="synthetic",
        command_override=[sys.executable, "-c", "print('wrapper-ok')"],
    )
    assert res2.ok is True and res2.stdout.strip() == "wrapper-ok"
