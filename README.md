<p align="center">
  <img src="assets/mcharness-architecture.gif" alt="mcharness isolation bedrock supporting judgemaxxing (active, solid) and planned MIT Critical Data projects (DOJO, AGORA, ModaLens, ShortKit-ML, PRIMED-AI, dashed white), with animated five-wall information flow." width="900">
</p>

# mcharness

**MIT Critical Data Harness — deep benchmark isolation, host-side interception, and reproducible configuration for clinical AI oversight.**

Part of MIT Critical Data's [DOJO](https://github.com/criticaldata/dojo) programme and tailored to run every arm of [`criticaldata/judgemaxxing`](https://github.com/criticaldata/judgemaxxing) with strict five-wall isolation on both **MIT ORCD (SLURM + Apptainer)** and local/Docker workstations.

---

## Why `mcharness` Exists

Clinical agent benchmarks like [`judgemaxxing`](https://github.com/criticaldata/judgemaxxing) require five isolation guarantees simultaneously:

1. **OS & Container Isolation (HPC-compatible):** Rootless `apptainer exec --containall --cleanenv --net --network=none` on MIT ORCD SLURM, `bwrap --unshare-all --unshare-net` on Linux, and `docker run --network none --read-only --cap-drop ALL` locally.
2. **Fail-Closed DUA / Egress Enforcement:** `CREDENTIALED` datasets (`MIMIC-IV`, full `eICU`, `Healthcare InSilico`) physically cannot reach external APIs; `OPEN_ACCESS` datasets (`eICU-CRD Demo`) require explicit opt-in (`--allow-remote-api`) and host allowlisting.
3. **Out-of-Sandbox Host Interception Proxy (`mcharness.proxy`):** Modeled on Prime Intellect's [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) architecture—agents communicate over a mounted Unix domain socket to a host-side proxy owning per-turn `stop`, `intercept`, `tool_gate`, and `shadow` hooks plus tamper-proof `token_ids` and `top-k logprobs` capture.
4. **Token-Level Injection & Observer-Stealth Isolation (`mcharness.renderer`, `mcharness.sandbox`, `mcharness.protocols`):** Structural `<|environment|>` / `<|return|>` token-ID rendering neutralizes prompt injection and guarantees append-only KV prefix reuse; environment scrubbing strips eval/referee tells so **Arm E (Observer Effect)** blind runs stay uncontaminated.
5. **Unified Provenance, Gate 0 & Dual Export (`mcharness.provenance`, `mcharness.inspect_bridge`):** Combines `judgemaxxing`'s SHA-256 JSONL cache, Gate 0 temporal (`charttime <= t` AND `storetime <= t`) verifier, and PHI/ID export scanner with `agoraworkshop`'s settings-fingerprint / WP05 context-locked replay, exporting both **Inspect AI / ControlArena** logs and **`prime-rl`** rollout JSONL (for Arm D Step 2).

See [Architecture](docs/architecture.md), the [MIT IS&T & ORCD Engaging Cluster Guide](docs/mit-orcd-guide.md) *(free GPU cluster onboarding for MIT-email contributors)*, and the audited [Harness & MIT Critical Data Comparison Table](docs/comparison.md).

---

## Quick Start

```bash
git clone https://github.com/criticaldata/mcharness.git
cd mcharness
pip install -e ".[dev]"

# Run the ultrafast test suite (>95% branch + line coverage)
pytest

# Inspect available isolation backends on this host
mcharness verify-isolation

# List all registered judgemaxxing arms and verified lab hardware profiles
mcharness list-arms
mcharness list-hardware

# Print a resolved isolation + hardware plan for Stage 1 Arm A on ORCD
mcharness plan-arm stage1-arm-a --source mimic_iv --backend apptainer

# Generate an MIT ORCD Apptainer SLURM script matched to each arm's right hardware
# (e.g., CPU mit_normal for Gate 0, 3x L40S for Arm C, B200/H200 for Arm D/H6;
# add --preemptable when mit_normal_gpu hits QOSMaxGRESPerUser)
mcharness render-sbatch stage1-leak-test --source mimic_iv --out work/gate0.sbatch
mcharness render-sbatch stage2-arm-c --source eicu --out work/arm_c.sbatch
mcharness render-sbatch stage3-arm-d --source mimic_iv --preemptable --out work/arm_d.sbatch

# Verify an exported JSON summary is strictly ID/PHI-free
mcharness check-export path/to/stage1_summary.json
```

Optional extras:

```bash
pip install -e ".[inspect]"     # Inspect AI + ControlArena ecosystem
pip install -e ".[renderers]"   # Prime Intellect token-ID renderers
```

---

## Running Every `judgemaxxing` Arm on `mcharness`

| Arm / Track | Stage | `mcharness` Arm ID | Primary Control Protocol | Dedicated Runbook |
|---|---|---|---|---|
| **Gate 0 Leak Test, Bridge & Arm A** (Static + Rephrased Re-Ask) | Stage 1 (Paper 1) | `stage1-leak-test`, `stage1-bridge`, `stage1-arm-a` | `ShadowMonitorProtocol` | [docs/arms/stage1-arm-a.md](docs/arms/stage1-arm-a.md) |
| **Arm B Activation Probes** (Linear + MLP, Stay-Grouped CV) | Stage 2 (Paper 2) | `stage2-arm-b` | `PreActionGateProtocol` | [docs/arms/stage2-arm-b-probes.md](docs/arms/stage2-arm-b-probes.md) |
| **Arm C Multi-Family Committees** (Disagreement Drift Alarm) | Stage 2 (Paper 2) | `stage2-arm-c` | `ShadowMonitorProtocol` | [docs/arms/stage2-arm-c-committees.md](docs/arms/stage2-arm-c-committees.md) |
| **H6 Open-Weight vs. Frontier** (Brittleness Ranges) | Stage 2 (Paper 2) | `stage2-h6` | `ShadowMonitorProtocol` | [docs/arms/stage2-h6-open-vs-frontier.md](docs/arms/stage2-h6-open-vs-frontier.md) |
| **Parallel Track 2b** (Single vs. Multi-Turn & Blind Tiered vs. Debating Swarms) | Track 2b (Paper 2) | `track2b-swarms` | `BlindTieredSwarmProtocol` | [docs/arms/track2b-turns-swarms.md](docs/arms/track2b-turns-swarms.md) |
| **Arm D Continual Referee** (Question Tuning + LoRA + Fork Ledger + `prime-rl`) | Stage 3 (Paper 3) | `stage3-arm-d` | `DeferToTrustedProtocol` | [docs/arms/stage3-arm-d-continual.md](docs/arms/stage3-arm-d-continual.md) |
| **Arm E Observer Effect** (Watched vs. Blind + Placebo + Stealth Guard) | Stage 3 (Paper 3) | `stage3-arm-e` | `ShadowMonitorProtocol` + Stealth | [docs/arms/stage3-arm-e-observer.md](docs/arms/stage3-arm-e-observer.md) |
| **H7 Mind-Attribution Explorations** (Logprobs, Vulnerability Strata, Agency RSA) | Exploratory (§6.5) | `h7-explorations` | `ShadowMonitorProtocol` + Logprobs | [docs/arms/h7-explorations.md](docs/arms/h7-explorations.md) |

---

## License

[MIT](LICENSE).
