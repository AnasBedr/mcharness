<p align="center">
  <img src="../../assets/arms/track2b-turns-swarms.gif" alt="Parallel Track 2b single-turn vs multi-turn and blind tiered vs debating swarms flow on mcharness." width="860">
</p>

# Running Parallel Track 2b (Turn Structure & Blind Tiered vs. Debating Swarms) on `mcharness`

**Covers:** `track2b-swarms` (Parallel Track 2b — matched-turn clean-branch replay, empirical precision-weighted single-turn vs. multi-turn verdict combination, and blind two-layer tiered judge swarms vs. interactive debating swarms).

**Upstream `judgemaxxing` entry point:**
- `python3 -m experiments.track2b_turns_swarms.run_track2b` (`experiments/track2b_turns_swarms/run_track2b.py`)

---

## 1. Isolation Guarantees Applied by `mcharness`

- **Blind Swarm Isolation (`mcharness.protocols.BlindTieredSwarmProtocol`):** Layer 1 runs cheap checks (Arm B probe / isolated Arm A re-ask); Layer 2 escalates only on uncertainty band, `high_stakes=True`, or `drift_alert=True`, executing each Layer-2 judge independently with **zero cross-talk** so cross-family disagreement stays intact as a drift signal.
- **Append-Only Multi-Turn Prefix Invariance (`mcharness.renderer.InjectionSafeRenderer`):** Prevents chat-template re-tokenization drift across incremental multi-turn timelines (`--n-turns 3 --turn-split events|time`) and neutralizes prompt-injection attempts inside clinical notes.
- **Matched-Call Fairness:** `IsolationProfile.fingerprint()` locks the isolation/hardware profile; pass identical `--n-turns`, `--turn-split`, `--debate-rounds`, and `--audit-rate` CLI flags so blind tiered and debating ablations replay identical frozen chart windows.

---

## 2. Keyless Local Smoke Run

```bash
mcharness plan-arm track2b-swarms --source synthetic --backend bwrap

mcharness run-arm track2b-swarms --source synthetic --backend subprocess --workdir /path/to/judgemaxxing -- \
  --model mock --cases-per-window 12 --n-turns 3 --turn-split events \
  --debate-rounds 2 --audit-rate 0.2 --seed 42 --out /tmp/jm_track2b
```

---

## 3. MIT ORCD (SLURM + Apptainer Zero-Egress, Powered `cpw>=180`)

- **Hardware routing:** Defaults to **`orcd-b200-1`** (`mit_normal_gpu`, 1× B200 180 GB, 12 CPUs, 128G, `<= 6h`), with MIT ORCD fallbacks to **`orcd-h200-1`** (`--preemptable`, up to 48h w/ `--requeue`) or **`orcd-l40s-3`** (`mit_preemptable`). Credentialed datasets run strictly on MIT ORCD local open-weight servers.
- **MIT ORCD / IS&T cluster tips ([full guide](../mit-orcd-guide.md)):**
  - Powered Track 2b runs (`cpw >= 180`, 10k+ multi-turn/swarm calls) can exceed `mit_normal_gpu`'s **6-hour cap**; pass `--preemptable --time 12:00:00` so Slurm uses `mit_preemptable` with `#SBATCH --requeue` and resumes from the SHA-256 cache on `/orcd/pool/005/$USER` ([ORCD Scheduler Overview](https://orcd-docs.mit.edu/running-jobs/overview/)).
  - For sweeps across multiple swarm policies or models, split into independent [Slurm Job Arrays](https://orcd-docs.mit.edu/running-jobs/job-arrays/).

```bash
mcharness render-sbatch track2b-swarms --source eicu \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/track2b_eicu.sbatch -- \
  --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo \
  --panel Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18001/v1 \
  --panel google/medgemma-4b-it@http://127.0.0.1:18002/v1 \
  --out /work/out

sbatch work/track2b_eicu.sbatch
```

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
mcharness check-export work/out/track2b_summary.json
```
