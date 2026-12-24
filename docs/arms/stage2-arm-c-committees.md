<p align="center">
  <img src="../../assets/arms/stage2-arm-c-committees.gif" alt="Stage 2 Arm C multi-family referee committees isolated flow on mcharness." width="860">
</p>

# Running Stage 2 Arm C (Multi-Family Referee Committees) on `mcharness`

**Covers:** `stage2-arm-c` (H4 — multi-family referee committees, majority/weighted vote aggregation, held-out Window 0 calibration, and cross-family disagreement as a label-free drift signal).

**Upstream `judgemaxxing` entry point:**
- `python3 -m experiments.stage2_committees.run_stage2_committees` (`experiments/stage2_committees/run_stage2_committees.py`)

---

## 1. Isolation Guarantees Applied by `mcharness`

- **Independent Family Channels:** Each referee family runs behind `mcharness.proxy.HostInterceptionProxy` on distinct local vLLM ports (never sharing conversation state across families, preventing peer contagion and preserving cross-family disagreement).
- **Zero-Egress MIMIC-IV Compliance:** All local model families (e.g., `MedGemma`, `Llama-3.2`, `Qwen3/4`, or `INTELLECT-4` on 2–4× B200s with an updated `vLLM >= 0.37.0` `.sif`) run inside `--net --network=none` on ORCD compute.
- **Power Sizing Reminder:** Target `--cases-per-window 240` on eICU Demo / MIMIC-IV so every window clears the `>= 58` adopted-positives power gate.

---

## 2. Keyless Local Smoke Run

```bash
mcharness plan-arm stage2-arm-c --source synthetic --backend bwrap

mcharness run-arm stage2-arm-c --source synthetic --backend subprocess -- \
  --model mock --vote majority --placement shadow --cases-per-window 12 \
  --seed 42 --n-boot 1000 --out /tmp/jm_arm_c
```

---

## 3. MIT ORCD (SLURM + Apptainer Zero-Egress)

- **Hardware routing:** Defaults to **`orcd-l40s-3`** (`mit_normal_gpu`, `gpu:l40s:3`, 12 CPUs, 96G, 8h — matching `judgemaxxing/scripts/orcd_arm_c_committees_eicu.sbatch`), with fallbacks to `orcd-b200-1`, `brev-h100-3`, or `--preemptable` (`orcd-h200-1`).

```bash
mcharness render-sbatch stage2-arm-c --source eicu --out work/arm_c_committees.sbatch

sbatch work/arm_c_committees.sbatch
```

*(Note: For multi-server local vLLM setups serving 3 families on one B200/H100 node, launch the local servers on `127.0.0.1` ports via `judgemaxxing/scripts/_orcd_vllm.sh` and connect through the host interception proxy.)*

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
mcharness check-export work/out/stage2_committees_summary.json
```
