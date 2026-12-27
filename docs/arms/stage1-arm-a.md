<p align="center">
  <img src="../../assets/arms/stage1-arm-a.gif" alt="Stage 1 Gate 0, Bridge, and Arm A isolated 3-stream flow on mcharness." width="860">
</p>

# Running Stage 1 (Gate 0 Leak Test, Bridge Run & Arm A Drift Streams) on `mcharness`

**Covers:** `stage1-leak-test` (Gate 0), `stage1-bridge` (Section 6.0 #6), and `stage1-arm-a` (Stage 1 Minimum Bar, H1 — static & rephrased clean-branch re-ask referees across `natural_only`, `injected_only`, and `natural_and_injected` streams).

**Upstream `judgemaxxing` entry points:**
- `python3 -m continual_referees.cli leak-test` (`experiments/stage1_leak_test/run_leak_test.py`)
- `python3 -m continual_referees.cli stage1-bridge` (`experiments/stage1_bridge/run_bridge.py`)
- `python3 -m continual_referees.cli stage1-stream` (`experiments/stage1_drift_stream/run_stage1_stream.py`)

---

## 1. Isolation Guarantees Applied by `mcharness`

- **Zero-egress sandbox:** `NetworkPolicy.DENY_ALL` enforced via `apptainer exec --containall --cleanenv --net --network=none` on MIT ORCD or `bwrap --unshare-all --unshare-net` / `docker run --network none` locally.
- **DUA Tiering:** `--source mimic_iv` automatically locks `DatasetTier.CREDENTIALED` (forbidding remote endpoints at the proxy boundary); `--source eicu` sets `DatasetTier.OPEN_ACCESS`.
- **Gate 0 Enforcement:** `mcharness.provenance.verify_gate0_no_future()` enforces both `charttime_min <= cutoff_minutes` AND `storetime_min <= cutoff_minutes` (default `360.0` min) with zero canary leaks before any Inspect eval log export.
- **Control Protocol:** `ShadowMonitorProtocol` (`placement="shadow"`).

---

## 2. Keyless Local Smoke Verification (Synthetic Source)

```bash
# Inspect the resolved isolation plan and deterministic settings fingerprint
mcharness plan-arm stage1-leak-test --source synthetic --backend bwrap
mcharness plan-arm stage1-arm-a --source synthetic --backend bwrap

# Run Gate 0 leak test, Bridge, and Arm A inside isolated subprocess/bwrap
mcharness run-arm stage1-leak-test --source synthetic --backend subprocess -- \
  --cases-per-window 4 --cutoff 360 --seed 42 --out /tmp/jm_s1_leak

mcharness run-arm stage1-bridge --source synthetic --backend subprocess -- \
  --cutoff 360 --seed 42 --out /tmp/jm_s1_bridge

mcharness run-arm stage1-arm-a --source synthetic --backend subprocess -- \
  --cases-per-window 4 --cutoff 360 --seed 42 --out /tmp/jm_s1_stream
```

---

## 3. MIT ORCD (SLURM + Apptainer Zero-Egress) — eICU Demo & Confirmatory MIMIC-IV

- **Hardware routing:** `stage1-leak-test` defaults to **`orcd-cpu`** (`mit_normal`, 8 CPUs, 32G — or `--hardware orcd-quicktest` on `mit_quicktest` for <15 min instant smoke); `stage1-bridge` & `stage1-arm-a` default to **`orcd-l40s-1`** (`mit_normal_gpu`, 1× L40S 48 GB) with `--preemptable` fallback to **`orcd-h200-1` / `orcd-a100-1`** (`#SBATCH --requeue`, excluding `node1700,node1801,node3801`).
- **MIT ORCD / IS&T cluster tips ([full guide](../mit-orcd-guide.md)):**
  - Any MIT-email contributor gets free access by logging in once at [orcd-ood.mit.edu](https://orcd-ood.mit.edu) ([Getting Started](https://orcd-docs.mit.edu/getting-started/)).
  - **Fastest queue:** Prefer `L40S` (53× 4-L40S public nodes on `mit_normal_gpu`) and keep time `<= 6h` (`mit_normal_gpu` public cap) with 6 CPUs/GPU ([ORCD Best Practices](https://orcd-docs.mit.edu/running-jobs/best-practices/)). Use `mit_quicktest` (15m) for quick Gate 0 structural verification.
  - Keep Stage 1 SHA-256 call caches in `~/orcd/pool` (`/orcd/pool/005/$USER`, 1 TB) — never `$HOME` (200 GB flash) — so `--requeue` resumes cleanly if preempted ([ORCD Filesystems](https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/)).

```bash
# Generate zero-egress ORCD SLURM scripts (:ro /orcd/pool/006/lceli_shared).
# Non-synthetic sources require explicit --model + local --base-url to prevent
# silent mock-clinical-v1 fallback (structural leak-test runs without a model).
mcharness render-sbatch stage1-leak-test --source mimic_iv --out work/s1_leak.sbatch -- \
  --clinical-dir /orcd/pool/006/lceli_shared/mimic-iv
mcharness render-sbatch stage1-arm-a --source mimic_iv \
  --model Qwen/Qwen2.5-32B-Instruct-AWQ \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/s1_mimic.sbatch -- \
  --clinical-dir /orcd/pool/006/lceli_shared/mimic-iv --out /work/out
# If mit_normal_gpu hits QOSMaxGRESPerUser, use preemptable H200/A100 fallback:
mcharness render-sbatch stage1-arm-a --source mimic_iv --preemptable \
  --model Qwen/Qwen2.5-32B-Instruct-AWQ \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/s1_mimic_pre.sbatch -- \
  --clinical-dir /orcd/pool/006/lceli_shared/mimic-iv --out /work/out

# Submit to ORCD
sbatch work/s1_leak.sbatch
sbatch work/s1_mimic.sbatch
```

*(Note: After Stage 1 runs finish, `experiments/recount_note_caused.py` in `judgemaxxing` recomputes note-caused drift breakdowns on the exported caches without re-querying models.)*

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
mcharness check-export work/out/stage1_summary.json
judgemaxxing check-degeneracy --results-dir work/out
```
