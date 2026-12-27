<p align="center">
  <img src="../../assets/arms/stage2-arm-c-committees.gif" alt="Stage 2 Arm C multi-family referee committees isolated flow on mcharness." width="860">
</p>

# Running Stage 2 Arm C (Multi-Family Referee Committees) on `mcharness`

**Covers:** `stage2-arm-c` (H4: multi-family referee committees, `majority` / `any` / `unanimous` vote aggregation, held-out Window 0 calibration, and cross-family disagreement as a label-free drift signal).

**Upstream `judgemaxxing` entry point:**
- `python3 -m experiments.stage2_committees.run_stage2_committees` (`experiments/stage2_committees/run_stage2_committees.py`)

---

## 1. Isolation Guarantees Applied by `mcharness`

- **Independent Family Channels (companion proxy API):** Each referee family runs on distinct local vLLM ports (and can optionally sit behind `mcharness.proxy.HostInterceptionProxy`), never sharing conversation state across families so cross-family disagreement remains intact as a drift signal. Also compatible with Stage 2's natural stale copy-forward cue lane (`continual_referees/stale_copy_forward.py`, merged in `judgemaxxing#16`).
- **Zero-Egress MIMIC-IV Compliance:** All local model families (e.g., `MedGemma`, `Llama-3.2`, `Qwen3/4`, or `INTELLECT-4` on 2–4× B200s with an updated `vLLM >= 0.37.0` `.sif`) run inside `--net --network=none` on ORCD compute.
- **Power & Family Sizing Reminder:** Target `--cases-per-window 240` on eICU Demo / MIMIC-IV so every window clears the `>= 58` adopted-positives power gate. For `h4_readable=True`, supply committee members from **at least 3 distinct model families**; if `--model` is a local checkpoint path or has no `org/` prefix, pass `--agent-family <FAMILY>` explicitly (`judgemaxxing#19`).

---

## 2. Keyless Local Smoke Run

```bash
mcharness plan-arm stage2-arm-c --source synthetic --backend bwrap

mcharness run-arm stage2-arm-c --source synthetic --backend subprocess --workdir /path/to/judgemaxxing -- \
  --model mock --vote majority --placement shadow --cases-per-window 12 \
  --seed 42 --n-boot 1000 --out /tmp/jm_arm_c
```

---

## 3. MIT ORCD (SLURM + Apptainer Zero-Egress)

- **Hardware routing:** Defaults to **`orcd-l40s-3`** on **`mit_preemptable`** (`gpu:l40s:3`, 12 CPUs, 96G, 8h, `#SBATCH --requeue`, excluding `node1700,node1801,node3801`), with fallbacks to **`orcd-l40s-2`** (`mit_normal_gpu`, 2 GPUs / `<= 6h`), **`orcd-b200-1`**, or **`orcd-h200-1`**.
- **MIT ORCD / IS&T cluster tips ([full guide](../mit-orcd-guide.md)):**
  - Public `mit_normal_gpu` caps jobs at **2 GPUs and 6 hours** ([ORCD Scheduler Overview](https://orcd-docs.mit.edu/running-jobs/overview/)), so 3-GPU / 8h multi-family committee runs belong on **`mit_preemptable`** (up to 4 GPUs / 48h) with `#SBATCH --requeue` + SHA-256 call cache resumption.
  - Keep CPU requests at `4 CPUs/GPU` (12 CPUs for 3× L40S) to match Slurm's per-GPU core reservation ([ORCD Best Practices](https://orcd-docs.mit.edu/running-jobs/best-practices/)).

```bash
mcharness render-sbatch stage2-arm-c --source eicu \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/arm_c_committees.sbatch -- \
  --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo \
  --member Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18001/v1 \
  --member google/medgemma-4b-it@http://127.0.0.1:18002/v1 \
  --out /work/out

sbatch work/arm_c_committees.sbatch
```

*(Note: For multi-server local vLLM setups serving 3 families on one B200/H100 node, launch the local servers on `127.0.0.1` ports via `judgemaxxing/scripts/_orcd_vllm.sh` and connect through the host interception proxy.)*

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
mcharness check-export work/out/stage2_committees_summary.json
```
