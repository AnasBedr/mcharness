<p align="center">
  <img src="../../assets/arms/stage3-arm-d-continual.gif" alt="Stage 3 Arm D continual referee, fork ledger, and prime-rl export flow on mcharness." width="860">
</p>

# Running Stage 3 Arm D (Continual Referee, Fork Ledger & `prime-rl` Export) on `mcharness`

**Covers:** `stage3-arm-d` (H3 — continual referee with question tuning + LoRA weight updates, Li & Kim counterfactual fork ledger `J(update) - J(hold)`, trigger comparison against River/ADWIN & DWM online baselines, and optional `prime-rl` rollout export).

**Upstream `judgemaxxing` entry point:**
- `judgemaxxing stage3-continual` (`experiments/stage3_continual/run_stage3_continual.py`)

---

## 1. Isolation Guarantees Applied by `mcharness`

- **Counterfactual Fork Isolation:** Every decision point branches identical frozen chart windows into `update` vs. `hold` trajectories tracked via `mcharness.provenance.ContextLockedReplayCell` (AGORA WP05 contract) so update-path state never bleeds into the hold control.
- **Control Protocol:** `DeferToTrustedProtocol` (`placement="later_check"` / `"gate"`).
- **Dual Export for Continual RL (`prime-rl`):** `mcharness.provenance.export_prime_rl_rollouts()` exports host-captured `(prompt_token_ids, completion_token_ids, top_k_logprobs, routed_experts, reward)` JSONL directly consumable by [`PrimeIntellect-ai/prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl) on 1-node ORCD B200/H100 recipes (e.g., `qwen4-35b-a3b`) when exploring RL judge updates beyond LoRA SFT.
- **Zero-Egress Weight Updates:** All judge LoRA adapters and checkpoints stay inside `/work` under `NetworkPolicy.DENY_ALL`.

---

## 2. Keyless Local Smoke Run

```bash
mcharness plan-arm stage3-arm-d --source synthetic --backend bwrap

# Warm-start requires >=10 positives and negatives per window (use cpw>=32, label-fraction 0.5)
mcharness run-arm stage3-arm-d --source synthetic --backend subprocess -- \
  --cases-per-window 32 --label-fraction 0.5 --out /tmp/jm_arm_d
```

---

## 3. MIT ORCD (SLURM + Apptainer Zero-Egress on B200 / H200 / H100)

- **Hardware routing:** Defaults to **`orcd-b200-1`** (`mit_normal_gpu`, 1× B200 180 GB, 12 CPUs, 128G, `<= 6h`, `torch >= 2.10` Blackwell guard) with `--preemptable` fallback to **`orcd-h200-1`** (141 GB Hopper, up to 48h, `#SBATCH --requeue`, excluding `node1700,node1801,node3801`).
- **MIT ORCD / IS&T cluster tips ([full guide](../mit-orcd-guide.md)):**
  - LoRA judge weight updates need `>= 80 GB VRAM` (`H200` 140 GB or `B200` 180 GB), which matches ORCD's official guideline reserving `H200` for large-model training ([ORCD Best Practices](https://orcd-docs.mit.edu/running-jobs/best-practices/), [PyTorch GPU Recipe](https://orcd-docs.mit.edu/recipes/torch-gpu-intermediate/)).
  - If running multi-window LoRA + `prime-rl` jobs exceeding **6 hours**, always pass `--preemptable --time 18:00:00` (uses `mit_preemptable` + `#SBATCH --requeue`) and checkpoint adapters to `/orcd/pool/005/$USER` (`~/orcd/scratch` for hot I/O, checking `cat ~/orcd/.quota`).

```bash
# Budget an 80-180 GB card (B200 or H200) for LoRA judge weight updates
mcharness render-sbatch stage3-arm-d --source eicu \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/arm_d_continual.sbatch -- \
  --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo --out /work/out
# Or preemptable H200 fallback on MIMIC-IV:
mcharness render-sbatch stage3-arm-d --source mimic_iv --preemptable \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/arm_d_pre.sbatch -- \
  --clinical-dir /orcd/pool/006/lceli_shared/mimic-iv --out /work/out

sbatch work/arm_d_continual.sbatch
```

Add `--no-weight-updates` to run Step 1 (question tuning only) as a fast ablation before full LoRA weight updates.

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
mcharness check-export work/out/stage3_continual_summary.json
```
