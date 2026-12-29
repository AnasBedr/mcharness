"""Verified MIT Critical Data hardware fleet registry and compatibility guards.

Encodes the actual compute resources documented across ``criticaldata/*``
repositories (MIT ORCD SLURM partitions & GPUs, shared NVIDIA Brev multi-H100
hosts, Modal overflow cloud GPUs, and local Apple Silicon / CPU workstations)
and enforces fail-closed compatibility checks for:

1. PhysioNet / MIMIC-IV DUA hardware eligibility: ``DatasetTier.CREDENTIALED``
   runs strictly on approved institutional MIT ORCD compute with local
   open-weight model servers (``vLLM``, ``llama.cpp``, ``Ollama``, or local
   ``transformers``) and blocks external cloud GPUs and personal laptops.
2. Blackwell ``sm_100`` / ``sm_120`` PyTorch version compatibility (prevents
   legacy ``torch 2.6.0+cu124`` failures on ORCD ``B200`` / ``RTX PRO 6000``).
3. Containerized ``vLLM`` version checks (prevents pairing legacy ORCD
   ``vllm-0.10.2.sif`` with models requiring ``vLLM >= 0.37``, e.g. INTELLECT-4).
4. Launch-time host checks: credentialed runs start only on an MIT ORCD compute
   node, whatever hardware profile was selected (``require_orcd_host_for_tier``).
5. Bad-node exclusions on ``mit_preemptable`` (``node1700,node1801,node3209,node3801,node4600``).
"""

from __future__ import annotations

import re
import socket
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mcharness.config import DatasetTier, SandboxBackend

DEFAULT_ORCD_SHARED_POOL = "/orcd/pool/006/lceli_shared"
# ORCD compute nodes are named ``node`` plus four digits, with an optional ``-c<n>``
# chassis suffix on H200/B200/B300 GPU nodes (e.g. ``node1806``, ``node3401-c1``,
# ``node5500-c1``, ``node5900-c1``), and mount lab storage under ``/orcd/pool``:
# https://orcd-docs.mit.edu/running-jobs/overview/
# https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/
ORCD_POOL_ROOT = "/orcd/pool"
_ORCD_COMPUTE_NODE_RE = re.compile(r"node\d{4}(?:-c\d+)?")
LEGACY_ORCD_VLLM_SIF = f"{DEFAULT_ORCD_SHARED_POOL}/models/gpu-arms/vllm-0.10.2.sif"
MODERN_ORCD_VLLM_SIF = f"{DEFAULT_ORCD_SHARED_POOL}/models/gpu-arms/vllm-0.37.0-nightly.sif"
ORCD_PREEMPTABLE_EXCLUDE: tuple[str, ...] = (
    "node1700",
    "node1801",
    "node3209",
    "node3801",
    "node4600",
)

# Verified MIT ORCD Engaging public partition caps (https://orcd-docs.mit.edu/running-jobs/overview/)
ORCD_PUBLIC_PARTITION_LIMITS: dict[str, tuple[int, int]] = {
    # partition -> (max_gpus, max_minutes)
    "mit_quicktest": (0, 15),
    "mit_normal": (0, 12 * 60),
    "mit_normal_gpu": (2, 6 * 60),
    "mit_preemptable": (4, 48 * 60),
}

_VLLM_VER_RE = re.compile(r"vllm[-_]?(\d+)\.(\d+)", re.IGNORECASE)
_SLURM_TIME_RE = re.compile(r"^(?:(?P<d>\d+)-)?(?P<h>\d+):(?P<m>\d{2}):(?P<s>\d{2})$")


@dataclass(frozen=True)
class HardwareProfile:
    """Declarative hardware target from MIT Critical Data's verified fleet."""

    profile_id: str
    platform: str  # "mit_orcd" | "nvidia_brev" | "modal_cloud" | "local_mac"
    backend: SandboxBackend
    gpu_sku: str
    gpu_count: int
    vram_gb_per_gpu: int
    cpus: int
    mem_gb: int
    cuda_arch: str  # "none" | "sm_80" | "sm_89" | "sm_90" | "sm_100" | "mps"
    allows_credentialed_data: bool
    partition: str | None = None
    gres: str | None = None
    exclude_nodes: tuple[str, ...] = ()
    default_container_image: str | None = None
    min_torch_version: tuple[int, int] = (2, 1)
    min_vllm_version: tuple[int, int] = (0, 10)
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.profile_id.strip():
            raise ValueError("HardwareProfile.profile_id must be non-empty")
        if self.gpu_count < 0 or self.vram_gb_per_gpu < 0:
            raise ValueError("gpu_count and vram_gb_per_gpu must be non-negative")
        if self.cpus <= 0 or self.mem_gb <= 0:
            raise ValueError("cpus and mem_gb must be positive")
        if self.platform == "mit_orcd" and not self.partition:
            raise ValueError("MIT ORCD hardware profiles require a SLURM partition")
        if self.platform != "mit_orcd" and self.allows_credentialed_data:
            raise ValueError(
                "Only approved institutional MIT ORCD compute may allow credentialed clinical data"
            )

    @property
    def total_vram_gb(self) -> int:
        return self.gpu_count * self.vram_gb_per_gpu

    @property
    def is_slurm(self) -> bool:
        return self.platform == "mit_orcd"

    @property
    def is_preemptable(self) -> bool:
        return self.partition == "mit_preemptable"

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["backend"] = self.backend.value
        raw["total_vram_gb"] = self.total_vram_gb
        return raw


HARDWARE_FLEET: dict[str, HardwareProfile] = {
    "orcd-quicktest": HardwareProfile(
        profile_id="orcd-quicktest",
        platform="mit_orcd",
        backend=SandboxBackend.APPTAINER,
        gpu_sku="none",
        gpu_count=0,
        vram_gb_per_gpu=0,
        cpus=4,
        mem_gb=16,
        cuda_arch="none",
        allows_credentialed_data=True,
        partition="mit_quicktest",
        gres=None,
        default_container_image=LEGACY_ORCD_VLLM_SIF,
        notes=(
            "Fast 15-min CPU-only mit_quicktest partition for Gate 0 smoke & "
            "export checks (zero GPU QOS)."
        ),
    ),
    "orcd-cpu": HardwareProfile(
        profile_id="orcd-cpu",
        platform="mit_orcd",
        backend=SandboxBackend.APPTAINER,
        gpu_sku="none",
        gpu_count=0,
        vram_gb_per_gpu=0,
        cpus=8,
        mem_gb=32,
        cuda_arch="none",
        allows_credentialed_data=True,
        partition="mit_normal",
        gres=None,
        default_container_image=LEGACY_ORCD_VLLM_SIF,
        notes=(
            "CPU-only ORCD node for Gate 0 leak tests, manifest checks, "
            "and prefetch (saves GPU QOS)."
        ),
    ),
    "orcd-l40s-1": HardwareProfile(
        profile_id="orcd-l40s-1",
        platform="mit_orcd",
        backend=SandboxBackend.APPTAINER,
        gpu_sku="L40S",
        gpu_count=1,
        vram_gb_per_gpu=48,
        cpus=6,
        mem_gb=48,
        cuda_arch="sm_89",
        allows_credentialed_data=True,
        partition="mit_normal_gpu",
        gres="gpu:l40s:1",
        default_container_image=LEGACY_ORCD_VLLM_SIF,
        notes="Workhorse 48 GB Ada GPU matching judgemaxxing Stage 1 & Arm E ORCD scripts.",
    ),
    "orcd-l40s-2": HardwareProfile(
        profile_id="orcd-l40s-2",
        platform="mit_orcd",
        backend=SandboxBackend.APPTAINER,
        gpu_sku="L40S",
        gpu_count=2,
        vram_gb_per_gpu=48,
        cpus=12,
        mem_gb=96,
        cuda_arch="sm_89",
        allows_credentialed_data=True,
        partition="mit_normal_gpu",
        gres="gpu:l40s:2",
        default_container_image=LEGACY_ORCD_VLLM_SIF,
        notes=(
            "2x L40S (96 GB total) within mit_normal_gpu public 2-GPU / 6h cap "
            "(53x 4-L40S nodes on Engaging)."
        ),
    ),
    "orcd-l40s-3": HardwareProfile(
        profile_id="orcd-l40s-3",
        platform="mit_orcd",
        backend=SandboxBackend.APPTAINER,
        gpu_sku="L40S",
        gpu_count=3,
        vram_gb_per_gpu=48,
        cpus=12,
        mem_gb=96,
        cuda_arch="sm_89",
        allows_credentialed_data=True,
        partition="mit_preemptable",
        gres="gpu:l40s:3",
        exclude_nodes=ORCD_PREEMPTABLE_EXCLUDE,
        default_container_image=LEGACY_ORCD_VLLM_SIF,
        notes=(
            "3x L40S (144 GB total) on mit_preemptable w/ --requeue (required for "
            "3-4 GPUs or >6h on public ORCD partitions)."
        ),
    ),
    "orcd-a100-1": HardwareProfile(
        profile_id="orcd-a100-1",
        platform="mit_orcd",
        backend=SandboxBackend.APPTAINER,
        gpu_sku="A100",
        gpu_count=1,
        vram_gb_per_gpu=80,
        cpus=8,
        mem_gb=64,
        cuda_arch="sm_80",
        allows_credentialed_data=True,
        partition="mit_preemptable",
        gres="gpu:a100:1",
        exclude_nodes=ORCD_PREEMPTABLE_EXCLUDE,
        default_container_image=LEGACY_ORCD_VLLM_SIF,
        notes="Preemptable 80 GB A100 fallback when mit_normal_gpu hits QOSMaxGRESPerUser.",
    ),
    "orcd-h100-1": HardwareProfile(
        profile_id="orcd-h100-1",
        platform="mit_orcd",
        backend=SandboxBackend.APPTAINER,
        gpu_sku="H100 NVL",
        gpu_count=1,
        vram_gb_per_gpu=94,
        cpus=8,
        mem_gb=64,
        cuda_arch="sm_90",
        allows_credentialed_data=True,
        partition="mit_normal_gpu",
        gres="gpu:h100:1",
        default_container_image=LEGACY_ORCD_VLLM_SIF,
        min_torch_version=(2, 6),
        notes=(
            "94 GB H100 NVL (CUDA 12.8, verified in synthetic-shortcuts) "
            "for Arm B probes & H7 RSA."
        ),
    ),
    "orcd-h200-1": HardwareProfile(
        profile_id="orcd-h200-1",
        platform="mit_orcd",
        backend=SandboxBackend.APPTAINER,
        gpu_sku="H200",
        gpu_count=1,
        vram_gb_per_gpu=141,
        cpus=8,
        mem_gb=96,
        cuda_arch="sm_90",
        allows_credentialed_data=True,
        partition="mit_preemptable",
        gres="gpu:h200:1",
        exclude_nodes=ORCD_PREEMPTABLE_EXCLUDE,
        default_container_image=LEGACY_ORCD_VLLM_SIF,
        min_torch_version=(2, 6),
        notes="141 GB Hopper H200 on mit_preemptable (verified in Modalens & TabularJEPA).",
    ),
    "orcd-b200-1": HardwareProfile(
        profile_id="orcd-b200-1",
        platform="mit_orcd",
        backend=SandboxBackend.APPTAINER,
        gpu_sku="B200",
        gpu_count=1,
        vram_gb_per_gpu=180,
        cpus=12,
        mem_gb=128,
        cuda_arch="sm_100",
        allows_credentialed_data=True,
        partition="mit_normal_gpu",
        gres="gpu:b200:1",
        default_container_image=MODERN_ORCD_VLLM_SIF,
        min_torch_version=(2, 10),
        min_vllm_version=(0, 34),
        notes="180 GB Blackwell B200 (used in judgemaxxing Arm D LoRA & H6 3-server vLLM).",
    ),
    "orcd-b200-2": HardwareProfile(
        profile_id="orcd-b200-2",
        platform="mit_orcd",
        backend=SandboxBackend.APPTAINER,
        gpu_sku="B200",
        gpu_count=2,
        vram_gb_per_gpu=180,
        cpus=24,
        mem_gb=256,
        cuda_arch="sm_100",
        allows_credentialed_data=True,
        partition="mit_normal_gpu",
        gres="gpu:b200:2",
        default_container_image=MODERN_ORCD_VLLM_SIF,
        min_torch_version=(2, 10),
        min_vllm_version=(0, 37),
        notes="2x B200 (360 GB VRAM) for self-hosted INTELLECT-4 MXFP8 (~296 GB) on MIMIC-IV.",
    ),
    "brev-h100-1": HardwareProfile(
        profile_id="brev-h100-1",
        platform="nvidia_brev",
        backend=SandboxBackend.BWRAP,
        gpu_sku="H100 80GB HBM3",
        gpu_count=1,
        vram_gb_per_gpu=80,
        cpus=16,
        mem_gb=128,
        cuda_arch="sm_90",
        allows_credentialed_data=False,
        default_container_image=None,
        min_torch_version=(2, 6),
        notes=(
            "Single H100 80GB external host for open-access/synthetic runs only "
            "(blocked for CREDENTIALED MIMIC-IV / full eICU; use MIT ORCD)."
        ),
    ),
    "brev-h100-3": HardwareProfile(
        profile_id="brev-h100-3",
        platform="nvidia_brev",
        backend=SandboxBackend.BWRAP,
        gpu_sku="H100 80GB HBM3",
        gpu_count=3,
        vram_gb_per_gpu=80,
        cpus=32,
        mem_gb=256,
        cuda_arch="sm_90",
        allows_credentialed_data=False,
        default_container_image=None,
        min_torch_version=(2, 6),
        notes=(
            "3x H100 80GB external host for open-access/synthetic runs only "
            "(blocked for CREDENTIALED MIMIC-IV / full eICU; use MIT ORCD)."
        ),
    ),
    "modal-overflow": HardwareProfile(
        profile_id="modal-overflow",
        platform="modal_cloud",
        backend=SandboxBackend.DOCKER,
        gpu_sku="Modal vLLM GPU",
        gpu_count=1,
        vram_gb_per_gpu=80,
        cpus=8,
        mem_gb=64,
        cuda_arch="sm_90",
        allows_credentialed_data=False,
        default_container_image="modal://vllm-0.28.0",
        min_vllm_version=(0, 28),
        notes="Open-access overflow pool (benchmaxxing pattern); HARD-BLOCKED on MIMIC-IV.",
    ),
    "local-mps": HardwareProfile(
        profile_id="local-mps",
        platform="local_mac",
        backend=SandboxBackend.SUBPROCESS,
        gpu_sku="Apple Silicon MPS (32 GB)",
        gpu_count=1,
        vram_gb_per_gpu=32,
        cpus=8,
        mem_gb=32,
        cuda_arch="mps",
        allows_credentialed_data=False,
        notes=(
            "Apple Silicon 32 GB unified memory (M1–M4 Pro, ~24 GB usable Metal) for "
            "synthetic/eICU Demo smoke & 4B–14B quantized models via Ollama/llama.cpp/MLX "
            "(blocked for CREDENTIALED MIMIC-IV / full eICU)."
        ),
    ),
    "local-mps-64": HardwareProfile(
        profile_id="local-mps-64",
        platform="local_mac",
        backend=SandboxBackend.SUBPROCESS,
        gpu_sku="Apple Silicon MPS (64 GB)",
        gpu_count=1,
        vram_gb_per_gpu=64,
        cpus=14,
        mem_gb=64,
        cuda_arch="mps",
        allows_credentialed_data=False,
        notes=(
            "Apple Silicon 64 GB unified memory (M2–M4 Max, ~48 GB usable Metal) for "
            "open-access eICU Demo 14B–32B Q4/Q8 via Ollama/llama.cpp/MLX & 11B bf16 Arm B "
            "probes w/ --device mps (blocked for CREDENTIALED MIMIC-IV / full eICU)."
        ),
    ),
    "local-mps-128": HardwareProfile(
        profile_id="local-mps-128",
        platform="local_mac",
        backend=SandboxBackend.SUBPROCESS,
        gpu_sku="Apple Silicon MPS (128 GB+)",
        gpu_count=1,
        vram_gb_per_gpu=128,
        cpus=16,
        mem_gb=128,
        cuda_arch="mps",
        allows_credentialed_data=False,
        notes=(
            "Apple Silicon 128–192 GB unified memory (M3/M4 Max 128 GB or M2/M3 Ultra, "
            "~96+ GB usable Metal) for open-access eICU Demo 70B Q4, 3-family quantized "
            "committees, or 11B LoRA Arm D w/ --device mps (blocked for CREDENTIALED)."
        ),
    ),
}


def get_hardware_profile(profile_id: str) -> HardwareProfile:
    """Return a registered hardware profile or raise KeyError."""
    if profile_id not in HARDWARE_FLEET:
        valid = ", ".join(sorted(HARDWARE_FLEET))
        raise KeyError(f"Unknown hardware profile {profile_id!r}. Valid profiles: {valid}")
    return HARDWARE_FLEET[profile_id]


def parse_vllm_version_from_image(image: str | None) -> tuple[int, int] | None:
    """Extract ``(major, minor)`` vLLM version from a ``.sif``/image name if present."""
    if not image:
        return None
    match = _VLLM_VER_RE.search(image)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)))


def parse_slurm_time_minutes(time_limit: str) -> int:
    """Parse ``HH:MM:SS`` or ``D-HH:MM:SS`` SLURM wall-time string into minutes."""
    match = _SLURM_TIME_RE.match(time_limit.strip())
    if not match:
        raise ValueError(f"Invalid SLURM time limit {time_limit!r}; expected [D-]HH:MM:SS")
    days = int(match.group("d") or 0)
    hours = int(match.group("h"))
    minutes = int(match.group("m"))
    seconds = int(match.group("s"))
    return days * 24 * 60 + hours * 60 + minutes + (1 if seconds > 0 else 0)


def parse_gres_gpu_count(gres: str | None) -> int:
    """Extract integer GPU count from a SLURM ``--gres`` spec such as ``gpu:l40s:3``."""
    if not gres:
        return 0
    parts = gres.split(":")
    try:
        return int(parts[-1])
    except ValueError as exc:
        raise ValueError(f"Cannot parse GPU count from gres={gres!r}") from exc


def validate_orcd_partition_limits(
    partition: str,
    *,
    gres: str | None,
    time_limit: str,
) -> None:
    """Fail closed if a job exceeds MIT ORCD Engaging public partition caps."""
    if partition not in ORCD_PUBLIC_PARTITION_LIMITS:
        return
    max_gpus, max_minutes = ORCD_PUBLIC_PARTITION_LIMITS[partition]
    req_gpus = parse_gres_gpu_count(gres)
    req_minutes = parse_slurm_time_minutes(time_limit)
    if req_gpus > max_gpus:
        raise ValueError(
            f"Requested {req_gpus} GPU(s) on {partition!r} exceeds MIT ORCD public limit "
            f"({max_gpus} GPU(s)); use mit_preemptable (up to 4 GPUs) or --preemptable."
        )
    if req_minutes > max_minutes:
        raise ValueError(
            f"Requested time {time_limit!r} ({req_minutes}m) on {partition!r} exceeds MIT ORCD "
            f"public limit ({max_minutes}m); use mit_preemptable (up to 48h) or shorten --time."
        )


def validate_hardware_for_run(
    hw: HardwareProfile,
    *,
    dataset_tier: DatasetTier,
    min_vram_gb: int = 0,
    torch_version: tuple[int, int] | None = None,
    required_vllm_version: tuple[int, int] | None = None,
    container_image_override: str | None = None,
) -> None:
    """Fail closed if ``hw`` violates DUA, VRAM, Blackwell Torch, or vLLM .sif rules."""
    if dataset_tier is DatasetTier.CREDENTIALED and not hw.allows_credentialed_data:
        raise PermissionError(
            f"Hardware profile {hw.profile_id!r} ({hw.platform}) is forbidden for "
            "CREDENTIALED clinical datasets (MIMIC-IV / full eICU)."
        )
    if min_vram_gb > hw.total_vram_gb:
        raise ValueError(
            f"Hardware profile {hw.profile_id!r} has {hw.total_vram_gb} GB VRAM, "
            f"below required {min_vram_gb} GB."
        )
    if torch_version is not None and torch_version < hw.min_torch_version:
        raise ValueError(
            f"PyTorch {torch_version[0]}.{torch_version[1]} is incompatible with "
            f"{hw.profile_id!r} ({hw.cuda_arch}); requires >= "
            f"{hw.min_torch_version[0]}.{hw.min_torch_version[1]}."
        )
    image = container_image_override or hw.default_container_image
    if required_vllm_version is not None:
        img_ver = parse_vllm_version_from_image(image)
        if img_ver is not None and img_ver < required_vllm_version:
            raise ValueError(
                f"Container image {image!r} provides vLLM {img_ver[0]}.{img_ver[1]}, "
                f"below required vLLM {required_vllm_version[0]}.{required_vllm_version[1]} "
                "(build an updated Apptainer .sif on ORCD)."
            )


def is_orcd_compute_node() -> bool:
    """Return True if this machine looks like an MIT ORCD compute node.

    Needs both the node name and the ``/orcd/pool`` mount, since other clusters
    also use names like ``node1234``. Login nodes return False.
    """
    short_name = socket.gethostname().split(".", 1)[0].lower()
    return bool(_ORCD_COMPUTE_NODE_RE.fullmatch(short_name)) and Path(ORCD_POOL_ROOT).is_dir()


def require_orcd_host_for_tier(dataset_tier: DatasetTier) -> None:
    """Refuse to start a credentialed run unless this machine is an ORCD compute node.

    Call this just before a run starts, not when rendering scripts or building
    profiles. It catches mistakes such as running MIMIC-IV on a laptop with an ORCD
    hardware profile; it does not stop someone who deliberately fakes the hostname.
    """
    if dataset_tier is DatasetTier.CREDENTIALED and not is_orcd_compute_node():
        raise PermissionError(
            "CREDENTIALED clinical datasets (MIMIC-IV / full eICU / Healthcare InSilico) run "
            "only on MIT ORCD compute nodes, and this machine does not look like one (expected "
            f"a hostname like 'node1806' and a {ORCD_POOL_ROOT} directory). Submit the run as an "
            "ORCD SLURM job, or use synthetic or open-access eICU Demo data here."
        )


def select_hardware_for_arm(
    recommended: str,
    fallbacks: Sequence[str],
    *,
    dataset_tier: DatasetTier,
    override: str | None = None,
    prefer_preemptable: bool = False,
    min_vram_gb: int = 0,
    torch_version: tuple[int, int] | None = None,
    required_vllm_version: tuple[int, int] | None = None,
) -> HardwareProfile:
    """Resolve and validate the best compatible hardware profile for an arm."""
    if override is not None:
        hw = get_hardware_profile(override)
        validate_hardware_for_run(
            hw,
            dataset_tier=dataset_tier,
            min_vram_gb=min_vram_gb,
            torch_version=torch_version,
            required_vllm_version=required_vllm_version,
        )
        return hw

    candidates = [get_hardware_profile(pid) for pid in (recommended, *fallbacks)]
    if prefer_preemptable:
        candidates = sorted(candidates, key=lambda p: (0 if p.is_preemptable else 1))

    errors: list[str] = []
    for cand in candidates:
        try:
            validate_hardware_for_run(
                cand,
                dataset_tier=dataset_tier,
                min_vram_gb=min_vram_gb,
                torch_version=torch_version,
                required_vllm_version=required_vllm_version,
            )
            return cand
        except (PermissionError, ValueError) as exc:
            errors.append(f"{cand.profile_id}: {exc}")

    raise ValueError(
        "No compatible hardware profile found for requested constraints: " + "; ".join(errors)
    )
