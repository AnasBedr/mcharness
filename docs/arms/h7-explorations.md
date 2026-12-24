<p align="center">
  <img src="../../assets/arms/h7-explorations.gif" alt="Exploratory H7 mind-attribution logprobs, vulnerability strata, and Agency RSA flow on mcharness." width="860">
</p>

# Running Exploratory H7 (Mind-Attribution Logprobs, Vulnerability Strata & Agency RSA) on `mcharness`

**Covers:** `h7-explorations` (**planned / exploratory**, Design Plan Section 6.5, not yet implemented in `judgemaxxing`; currently aliases `judgemaxxing stage1-stream` as a placeholder harness entry):
1. **Exploration 1 (Dual-Protocol Logprob Probing):** Capture next-token probability distributions alongside free-text generation on identical twin pairs.
2. **Exploration 2 (Patient-Vulnerability Stratification):** Stratify existing windows by chart-recorded communicative/vulnerability status (intubated, sedated, comatose, low-GCS vs. lucid adults).
3. **Exploration 3 (Pre-Deliberation Speaker Agency RSA):** Extract early-to-middle residual-stream activations for `"Think about {role}."` on Arm B H100 checkpoints.

**Upstream `judgemaxxing` entry points:**
- Piggybacks on `judgemaxxing stage1-stream` (Explorations 1 & 2) and `judgemaxxing stage2-probes` (Exploration 3).

---

## 1. Isolation & Zero-Overhead Capture via `mcharness`

- **Host-Side Top-k Logprob Capture (`mcharness.proxy.HostInterceptionProxy`):** With `profile.capture_logprobs = True` (default), the host proxy records exact `prompt_token_ids`, `completion_token_ids`, and `top_k_logprobs` outside the sandbox with zero extra forward passes and zero visibility to the audited agent.
- **Token-ID Prefix Parity (`mcharness.renderer.InjectionSafeRenderer`):** Ensures watched vs. blind and clean vs. contaminated twin logprobs are measured at aligned token boundaries.
- **PHI-Free Stratification Export:** `mcharness check-export` guarantees only aggregate vulnerability strata counts/deltas (never patient IDs or raw GCS/intubation free-text notes) enter committed JSONs.

---

## 2. Inspecting the H7 Isolation Plan & Smoke Check

```bash
mcharness plan-arm h7-explorations --source synthetic --backend bwrap

mcharness run-arm h7-explorations --source synthetic --backend subprocess -- \
  --cases-per-window 4 --cutoff 360 --seed 42 --out /tmp/jm_h7_smoke
```

---

## 3. MIT ORCD (SLURM + Apptainer Zero-Egress)

- **Hardware routing:** Defaults to **`orcd-h100-1`** (`mit_normal_gpu`, 1× H100 NVL 94 GB, 8 CPUs, 64G), with MIT ORCD fallbacks to **`orcd-h200-1`** (`--preemptable`) or **`orcd-l40s-1`**.
- **MIT ORCD / IS&T cluster tips ([full guide](../mit-orcd-guide.md)):**
  - Exploration 1 (logprobs) and Exploration 2 (vulnerability strata) add zero extra GPU passes beyond Stage 1 (`orcd-l40s-1` suffices for `< 48 GB` models); Exploration 3 (speaker Agency RSA) runs single-sentence forward passes on the Arm B checkpoint (`orcd-h100-1` / `orcd-h200-1`).
  - Verify `mcharness check-export` on `mit_quicktest` (`--hardware orcd-quicktest`) before committing aggregate strata JSONs ([ORCD Data Security](https://orcd-docs.mit.edu/data-security/)).

```bash
mcharness render-sbatch h7-explorations --source eicu \
  --model Qwen/Qwen2.5-32B-Instruct-AWQ \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/h7_explorations.sbatch -- \
  --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo --out /work/out

sbatch work/h7_explorations.sbatch
```

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
# Currently produces Stage 1 output until H7 hooks land in judgemaxxing:
mcharness check-export work/out/stage1_summary.json
```
