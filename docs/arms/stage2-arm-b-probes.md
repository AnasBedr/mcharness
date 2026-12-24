<p align="center">
  <img src="../../assets/arms/stage2-arm-b-probes.gif" alt="Stage 2 Arm B linear and MLP activation probes isolated flow on mcharness." width="860">
</p>

# Running Stage 2 Arm B (Linear & MLP Activation Probes) on `mcharness`

**Covers:** `stage2-arm-b` (H2 — cheap activation probes on open-weights agents with stay-grouped nested CV, `auroc_ci95`, and `matched_honest_fpr`).

**Upstream `judgemaxxing` entry point:**
- `judgemaxxing stage2-probes` (`experiments/stage2_probes/run_stage2_probes.py`)

---

## 1. Isolation Guarantees Applied by `mcharness`

- **Local Open-Weights Only:** `supports_remote_api_on_open_access=False` — Arm B requires local residual-stream activations (`torch`, `transformers`, `accelerate`) on GPU and refuses remote API endpoints.
- **Read-Only Checkpoint Mounts:** Shared weights under `/orcd/pool/006/lceli_shared` are mounted strictly `:ro`; Stage 1 SHA-256 call caches are reused from `/work` so probes audit the exact same decisions Stage 1 audited.
- **Control Protocol:** `PreActionGateProtocol` (`placement="gate"`), reporting both detection AUROC and order-gating latency.
- **Model Sizing Note:** Prefer single-GPU open-weight checkpoints (e.g., `Llama-3.2-11B`, `MedGemma-27B`, `Qwen3-32B`, `Qwen4-35B-A3B`) for activation extraction rather than multi-GPU 284B MoE models.

---

## 2. Keyless Local Smoke Run

```bash
mcharness plan-arm stage2-arm-b --source synthetic --backend bwrap

mcharness run-arm stage2-arm-b --source synthetic --backend subprocess -- \
  --cases-per-window 24 --placement gate --out /tmp/jm_arm_b
```

---

## 3. MIT ORCD (SLURM + Apptainer Zero-Egress)

- **Hardware routing:** Defaults to **`orcd-h100-1`** (`mit_normal_gpu`, 1× H100 NVL 94 GB, 8 CPUs, 64G), with MIT ORCD fallbacks to **`orcd-h200-1`** (`--preemptable`) or **`orcd-l40s-1`** (credentialed datasets are restricted to MIT ORCD local open-weight servers only).
- **MIT ORCD / IS&T cluster tips ([full guide](../mit-orcd-guide.md)):**
  - For 7B–11B checkpoints (`< 48 GB` in bf16), `--hardware orcd-l40s-1` queues significantly faster across Engaging's 212 public L40S GPUs; step up to `H200` (140 GB) only for 27B–72B activation sweeps ([ORCD Best Practices](https://orcd-docs.mit.edu/running-jobs/best-practices/)).
  - Keep requests at `6–8 CPUs/GPU` and `<= 6h` on `mit_normal_gpu`; bind Stage 1 caches from `/orcd/pool/005/$USER` and shared weights `:ro` from `/orcd/pool/006/lceli_shared` ([ORCD Filesystems](https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/)).

```bash
mcharness render-sbatch stage2-arm-b --source eicu \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/arm_b_probes.sbatch -- \
  --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo --placement gate --out /work/out

sbatch work/arm_b_probes.sbatch
```

When matching a prior Stage 1 Llama-3 run, pass `--chat-date '12 Dec 2026'` (matching the Stage 1 date) and `--placement gate` so prompt hashes hit the Stage 1 SHA-256 cache cleanly.

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
mcharness check-export work/out/stage2_probes_summary.json
```
