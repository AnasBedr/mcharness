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

## 3. MIT ORCD (SLURM + Apptainer Zero-Egress on H100/B200)

```bash
# Budget an 80GB+ card (H100 or B200) for LoRA judge weight updates
mcharness render-sbatch stage3-arm-d \
  --source eicu \
  --partition mit_normal_gpu \
  --gres gpu:b200:1 \
  --mem 128G \
  --time 06:00:00 \
  --out work/arm_d_continual.sbatch

sbatch work/arm_d_continual.sbatch
```

Add `--no-weight-updates` to run Step 1 (question tuning only) as a fast ablation before full LoRA weight updates.

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
mcharness check-export work/out/stage3_continual_summary.json
```
