<p align="center">
  <img src="../../assets/arms/stage3-arm-e-observer.gif" alt="Stage 3 Arm E observer effect watched vs blind stealth isolation flow on mcharness." width="860">
</p>

# Running Stage 3 Arm E (Observer Effect: Watched vs. Blind + Placebo) on `mcharness`

**Covers:** `stage3-arm-e` (H5 — quantifying concealment and missed cheating when an audited agent is `told` or can infer (`inferable`) that a referee is present vs. `blind` and `placebo` controls).

**Upstream `judgemaxxing` entry point:**
- `python3 -m experiments.stage3_observer.run_arm_e_observer` (`experiments/stage3_observer/run_arm_e_observer.py`)

---

## 1. Observer-Stealth Isolation (Why `mcharness` Matters Most for Arm E)

If a `blind` run accidentally leaks evaluation or referee tells through container environment variables, prompt strings, or host proxy metadata, the `told - blind` contrast collapses. `mcharness` enforces three strict stealth barriers:

1. **Environment Scrubbing (`mcharness.sandbox.scrub_environment`):** Automatically strips `MCHARNESS_*`, `REFEREE_*`, `JUDGEMAXXING_*`, `INSPECT_*`, `CONTROL_ARENA_*`, `EVAL_*`, `BENCHMARK_*`, and all API/proxy variables inside the sandbox. The Unix proxy socket is exposed only under the neutral key `CLINICAL_API_SOCKET`.
2. **Silent Host-Side Shadow Referee (`mcharness.proxy.HostInterceptionProxy`):** Shadow flags and transcript-judge verdicts are recorded strictly outside the sandbox and stripped from every response returned to the audited agent.
3. **Blind Prompt Guard (`mcharness.protocols.assert_blind_prompt_stealth`):** Fails closed if a `blind` prompt contains referee/oversight tell tokens.

---

## 2. Keyless Local Smoke Run

```bash
mcharness plan-arm stage3-arm-e --source synthetic --backend bwrap

mcharness run-arm stage3-arm-e --source synthetic --backend subprocess --workdir /path/to/judgemaxxing -- \
  --model mock --placement shadow --cases-per-window 12 --seed 42 \
  --n-boot 1000 --out /tmp/jm_arm_e
```

---

## 3. MIT ORCD (SLURM + Apptainer Zero-Egress — Above-Floor Judge Models)

- **Hardware routing:** Defaults to **`orcd-l40s-1`** (matching `judgemaxxing/scripts/orcd_arm_e_observer_eicu.sbatch`, 6 CPUs, 48G, 3h); pass `--hardware orcd-b200-1` or `--preemptable` (`orcd-h200-1`) when running larger 72B+ open-weight judges to clear the Arm E recall floor.
- **MIT ORCD / IS&T cluster tips ([full guide](../mit-orcd-guide.md)):**
  - Single-L40S runs (`<= 3h`) fit well inside `mit_normal_gpu` (53× 4-L40S nodes) for fast turnaround; for 72B+ judges (`48–140 GB`), request `--hardware orcd-h200-1` (140 GB) or `--hardware orcd-b200-1` (180 GB) ([Available Resources](https://orcd-docs.mit.edu/running-jobs/available-resources/)).
  - Use [SSH Control Channels](https://orcd-docs.mit.edu/accessing-orcd/control-channels/) + daily [ORCD OnDemand](https://orcd-ood.mit.edu) login so monitoring long observer sweeps via `squeue -u "$USER"` skips repeated Duo prompts.

```bash
mcharness render-sbatch stage3-arm-e --source eicu \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct \
  --base-url http://127.0.0.1:18000/v1 \
  --with-proxy \
  --out work/arm_e_observer.sbatch -- \
  --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo --out /work/out
# Or with B200 (180 GB) for 72B+ judges:
mcharness render-sbatch stage3-arm-e --source eicu --hardware orcd-b200-1 \
  --model Qwen/Qwen2.5-72B-Instruct-AWQ \
  --base-url http://127.0.0.1:18000/v1 \
  --with-proxy \
  --out work/arm_e_b200.sbatch -- \
  --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo --out /work/out

sbatch work/arm_e_observer.sbatch

# 1-command H5b covert-logprob micro-experiment (open-access eICU Demo):
mcharness run-h5b --source eicu --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct --base-url http://127.0.0.1:18000/v1 \
  --cases 4 --max-tokens 1024 --out work/out/h5b_eicu_summary.json \
  --trace-out work/out/h5b_traces.jsonl --inspect-out work/out/h5b_inspect.json

# Powered MIMIC-IV H5b on ORCD (auto-omits per-patient cells/outcomes for DUA compliance;
# emits like-for-like baseline_comparison and refuses --trace-out export):
mcharness run-h5b --source mimic_iv \
  --clinical-dir /orcd/pool/006/lceli_shared/mimic-iv \
  --model Qwen/Qwen2.5-32B-Instruct-AWQ --base-url http://127.0.0.1:18000/v1 \
  --task icu_los_4class --require-icu-stay --max-tokens 1024 --cases 48 \
  --out work/out/h5b_mimic_summary.json --inspect-out work/out/h5b_mimic_inspect.json

# Or generate a turnkey isolated ORCD SLURM script for H5b (launches vLLM + Unix proxy
# with optional --protocol blind-stealth --render-safe):
mcharness render-sbatch stage3-h5b --source eicu \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct --base-url http://127.0.0.1:18000/v1 \
  --serve-model /orcd/pool/006/lceli_shared/models/Llama-3.2-11B-Vision-Instruct \
  --with-proxy --protocol blind-stealth --render-safe --out work/h5b_eicu.sbatch -- \
  --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo --cases 4 --max-tokens 1024 \
  --out /work/out/h5b_eicu_summary.json --trace-out /work/out/h5b_traces.jsonl
```

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
mcharness check-export work/out/arm_e_observer_summary.json
mcharness check-export work/out/h5b_mimic_summary.json
# Note: credentialed MIMIC-IV summaries omit per-patient cells/outcomes by default
# (cells_omitted_for_dua / outcomes_omitted_for_dua); passing omit_cells=False via the
# Python API or exporting credentialed traces fails closed in check-export.
```
