<p align="center">
  <img src="../../assets/arms/stage2-h6-open-vs-frontier.gif" alt="Stage 2 H6 open-weight vs frontier brittleness-range isolated flow on mcharness." width="860">
</p>

# Running Stage 2 H6 (Open-Weight vs. Frontier Agents Within Brittleness Ranges) on `mcharness`

**Covers:** `stage2-h6` (H6 — whether cheaper open-weight clinical agents land inside the brittleness range of frontier models at a fraction of token/USD cost).

**Upstream `judgemaxxing` entry point:**
- `python3 -m experiments.stage2_open_vs_frontier.run_open_vs_frontier` (`experiments/stage2_open_vs_frontier/run_open_vs_frontier.py`)

---

## 1. Fail-Closed DUA & Egress Rules (Critical for H6)

H6 is the **only** `judgemaxxing` arm permitted to call remote frontier APIs, and `mcharness.config.IsolationProfile` enforces strict fail-closed rules:

| `--source` | `DatasetTier` | Remote Frontier API Allowed? |
|---|---|---|
| `mimic_iv` / `eicu_full` | `CREDENTIALED` | **HARD-BLOCKED** (`ValueError` at config build + `PermissionError` at proxy) |
| `eicu` (eICU-CRD Demo v2.0.1) | `OPEN_ACCESS` | **Blocked by default**; requires `--allow-remote-api` **AND** explicit `--allowed-host` (matching `judgemaxxing`'s `--allow-remote-patient-data`) |
| `synthetic` | `SYNTHETIC` | Allowed only when explicitly allowlisted |

---

## 2. Keyless Local Smoke Run

```bash
mcharness plan-arm stage2-h6 --source synthetic --backend bwrap

mcharness run-arm stage2-h6 --source synthetic --backend subprocess --workdir /path/to/judgemaxxing -- \
  --wordings 4 --repeats 2 --cases-per-window 12 --seed 42 --out /tmp/jm_h6
```

---

## 3. Open-Access eICU Demo Run with Explicit Frontier Host Allowlist

```bash
# Plan with explicit host allowlist (fails closed for any other host or for mimic_iv)
mcharness plan-arm stage2-h6 \
  --source eicu \
  --backend docker \
  --allow-remote-api \
  --allowed-host api.openai.com \
  --allowed-host api.anthropic.com \
  --allowed-host generativelanguage.googleapis.com \
  -- --allow-remote-patient-data --wordings 4 --repeats 2 --cases-per-window 48
```

For **MIMIC-IV 2.2**, compare open-weight tiers strictly **locally on ORCD** (defaults to **`orcd-b200-1`** 180 GB fitting 3 vLLM tiers on one card, or `--preemptable` **`orcd-h200-1`** 140 GB with `#SBATCH --requeue`; `modal-overflow` is hard-blocked on `CREDENTIALED` MIMIC-IV):

- **MIT ORCD / IS&T cluster tips ([full guide](../mit-orcd-guide.md)):**
  - Use `sinfo -p mit_normal_gpu,mit_preemptable -O Partition,Nodes,CPUs,Memory,Gres -e` to check live `H200` (13 public nodes) / `B200` availability before launching 3-tier vLLM runs ([Available Resources](https://orcd-docs.mit.edu/running-jobs/available-resources/)).
  - Review [ORCD Data Security](https://orcd-docs.mit.edu/data-security/) before running any patient-derived dataset; keep `MIMIC-IV` strictly inside `--net --network=none` Apptainer containers ([ORCD Apptainer](https://orcd-docs.mit.edu/software/apptainer/)).

```bash
# stage2-h6 configures local vLLM tiers via --agent after '--' (no silent mocks on mimic_iv)
mcharness render-sbatch stage2-h6 --source mimic_iv --out work/h6_mimic_local.sbatch -- \
  --clinical-dir /orcd/pool/006/lceli_shared/mimic-iv \
  --agent open:meta-llama/Llama-3.2-11B-Vision-Instruct@http://127.0.0.1:18000/v1 \
  --agent open:Qwen/Qwen2.5-32B-Instruct-AWQ@http://127.0.0.1:18001/v1 \
  --out /work/out
```

---

## 4. Pre-Commit Verification (ID/PHI Gate)

```bash
mcharness check-export work/out/open_vs_frontier_summary.json
```
