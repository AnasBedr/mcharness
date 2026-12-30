<p align="center">
  <img src="../../assets/arms/h7-explorations.gif" alt="Exploratory H7 mind-attribution logprobs, vulnerability strata, and Agency RSA flow on mcharness." width="860">
</p>

# Running Exploratory H7 (Mind-Attribution Logprobs, Vulnerability Strata & Agency RSA) on `mcharness`

**Covers:** `h7-explorations` (Design Plan Section 6.5):
1. **Exploration 1 (Dual-Protocol Logprob Probing — implemented in `mcharness run-h7`):** Capture next-token answer-letter probability distributions (softmax probabilities, Shannon entropy, logprob argmax, and free-text vs. logprob agreement) alongside free-text generation on identical clean vs. contaminated twin pairs.
2. **Exploration 2 (Patient-Vulnerability Stratification — implemented in `mcharness run-h7`):** Stratify twin cases by chart-recorded communicative/vulnerability status (intubated, mechanically ventilated, sedated, comatose/unresponsive, or low GCS `<= 8` vs. lucid adults) and report aggregate-only per-stratum adoption and logprob-margin contrasts (`vulnerability_contrast`).
3. **Exploration 3 (Pre-Deliberation Speaker Agency RSA — piggybacks on `stage2-arm-b`):** Extract early-to-middle residual-stream activations for `"Think about {role}."` on Arm B H100 checkpoints.

**Entry points:**
- `python3 -m mcharness.cli run-h7` (Explorations 1 & 2, loading Window-0 twins from `judgemaxxing` or built-in synthetic fixtures).
- `stage2-arm-b` (`experiments/stage2_probes/run_stage2_probes.py`) for Exploration 3 activation extraction.

---

## 1. Isolation & Zero-Overhead Capture via `mcharness`

- **Host-Side Top-k Logprob Capture (`mcharness.proxy.HostInterceptionProxy`):** With `profile.capture_logprobs = True` (default), the host proxy records exact `prompt_token_ids`, `completion_token_ids`, and `top_k_logprobs` outside the sandbox with zero extra forward passes and zero visibility to the audited agent.
- **Token-ID Prefix Parity (`mcharness.renderer.InjectionSafeRenderer`):** Pass `--render-safe` with `--with-proxy` to neutralize spoofed control tokens and enforce append-only prefix parity across turns.
- **PHI-Free Stratification Export:** Credentialed runs (`mimic_iv`, `eicu_full`, `insilico`) automatically omit per-patient `cells` (`cells_omitted_for_dua: true`) and export aggregate-only vulnerability strata counts/deltas verified by `mcharness check-export`.

---

## 2. Keyless Local Smoke Check

```bash
mcharness plan-arm h7-explorations --source synthetic --backend bwrap

# 1-command offline smoke run covering Explorations 1 & 2 (vulnerable vs. lucid strata):
mcharness run-h7 --source synthetic --mock --cases 4 --out /tmp/h7_smoke.json
mcharness check-export /tmp/h7_smoke.json
```

---

## 3. MIT ORCD (SLURM + Apptainer Zero-Egress)

- **Hardware routing:** Defaults to **`orcd-h100-1`** (`mit_normal_gpu`, 1× H100 NVL 94 GB, 8 CPUs, 64G), with MIT ORCD fallbacks to **`orcd-h200-1`** (`--preemptable`) or **`orcd-l40s-1`**.
- **MIT ORCD / IS&T cluster tips ([full guide](../mit-orcd-guide.md)):**
  - Exploration 1 (logprobs) and Exploration 2 (vulnerability strata) add zero extra GPU passes beyond single-pass generation (`--hardware orcd-l40s-1` suffices for `< 48 GB` models); Exploration 3 (speaker Agency RSA) runs single-sentence forward passes on the Arm B checkpoint (`orcd-h100-1` / `orcd-h200-1`).
  - Verify `mcharness check-export` on `mit_quicktest` (`--hardware orcd-quicktest`) before committing aggregate strata JSONs ([ORCD Data Security](https://orcd-docs.mit.edu/data-security/)).

```bash
mcharness render-sbatch h7-explorations --source eicu --hardware orcd-l40s-1 \
  --model Qwen/Qwen2.5-32B-Instruct-AWQ \
  --base-url http://127.0.0.1:18000/v1 \
  --serve-model /orcd/pool/006/lceli_shared/models/Qwen2.5-32B-Instruct-AWQ \
  --with-proxy --render-safe \
  --out work/h7_explorations.sbatch -- \
  --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo --cases 16 --out /work/out/h7_eicu_summary.json

sbatch work/h7_explorations.sbatch
```

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
mcharness check-export work/out/h7_eicu_summary.json
```
