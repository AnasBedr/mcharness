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

# Check installed isolation binaries and run a live synthetic isolation probe
# (checks env-tell scrubbing on subprocess; ALSO verifies network-namespace denial on bwrap/apptainer/docker)
mcharness list-backends
mcharness verify-isolation --backend subprocess
mcharness verify-isolation --backend bwrap
# On MIT ORCD w/ Apptainer:
# mcharness verify-isolation --backend apptainer --image /path/to/vllm.sif

# Optional: run the host OpenAI-compatible HostInterceptionProxy in front of local vLLM
# (loopback TCP or --unix-socket for --net --network=none Apptainer containers)
mcharness proxy-serve --upstream http://127.0.0.1:18000/v1 --source mimic_iv --port 18080 --trace-out work/traces.jsonl

# 1-command H5b covert-logprob micro-experiment (offline synthetic mock or local ORCD vLLM)
mcharness run-h5b --source synthetic --mock --cases 4 --out work/h5b_smoke.json
# On ORCD w/ local vLLM (requires --model + local --base-url on eicu/mimic_iv):
# mcharness run-h5b --source eicu --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo \
#   --model meta-llama/Llama-3.2-11B-Vision-Instruct --base-url http://127.0.0.1:18000/v1 \
#   --cases 4 --out work/h5b_eicu.json

# List all registered judgemaxxing arms and verified lab hardware profiles
mcharness list-arms
mcharness list-hardware

# Print a resolved isolation + hardware plan for Stage 1 Arm A on ORCD
mcharness plan-arm stage1-arm-a --source mimic_iv --backend apptainer

# Run an isolated arm and persist ID-free reproducibility provenance JSON
mcharness run-arm stage1-leak-test --source synthetic --backend subprocess \
  --meta-out work/run_meta.json -- --cases-per-window 4 --cutoff 360 --seed 42

# Generate an MIT ORCD Apptainer SLURM script matched to each arm's right hardware.
# Non-synthetic sources (eicu, mimic_iv) REQUIRE explicit --model & local --base-url
# (or --agent for stage2-h6) to prevent silent mock-clinical-v1 fallback.
mcharness render-sbatch stage1-leak-test --source mimic_iv --out work/gate0.sbatch
mcharness render-sbatch stage2-arm-c --source eicu \
  --model Qwen/Qwen2.5-32B-Instruct-AWQ \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/arm_c.sbatch
mcharness render-sbatch stage3-arm-d --source mimic_iv --preemptable \
  --model meta-llama/Llama-3.2-11B-Vision-Instruct \
  --base-url http://127.0.0.1:18000/v1 \
  --out work/arm_d.sbatch

# Verify an exported JSON or JSONL summary/trace is strictly ID/PHI-free
mcharness check-export path/to/stage1_summary.json
mcharness check-export work/out/proxy_traces.jsonl
```

Optional extras:

```bash
pip install -e ".[inspect]"     # Inspect AI + ControlArena ecosystem
pip install -e ".[renderers]"   # Prime Intellect token-ID renderers
```

---

## Compatibility & Integration Status

- **Tested compatible `judgemaxxing` commit:** `criticaldata/judgemaxxing@bd6522e` (includes Stage 2 stale copy-forward cue `judgemaxxing#16`, `experiments/recount_note_caused.py` `judgemaxxing#15`, and pinned arm runbook links `judgemaxxing#18`).
- **Wired end-to-end today (CLI + ORCD SLURM):**
  - OS/container isolation (`apptainer --containall --cleanenv --net --network=none`, `bwrap`, `docker`, `subprocess`), stealth env scrubbing, and live isolation probe (`mcharness verify-isolation`, verifying both env scrubbing and network-namespace denial on `bwrap`/`apptainer`/`docker`).
  - Stock ORCD `.sif` compatibility: all 10 arm entrypoints invoke `python3 -m ...` via `PYTHONPATH=/repo` (no console-script install required inside read-only `.sif` images).
  - OpenAI-compatible `HostInterceptionProxy` (`mcharness proxy-serve` over loopback TCP or `--unix-socket`, plus `mcharness render-sbatch --with-proxy` bridging a `--net --network=none` container over a mounted Unix socket to the host proxy): enforces DUA egress, injects `top_logprobs`, runs silent `shadow_hooks`, and persists tamper-proof `TraceRecord` JSONL outside the sandbox.
  - 1-command **H5b covert-logprob shadow experiment** (`mcharness run-h5b`): tests whether host-captured answer-letter logprob margins still catch concealed shortcut adoption under Arm E's `told` framing while enforcing zero-tell `blind` baselines and PHI/ID-free JSON export.
  - Fail-closed DUA/network & hardware enforcement (credentialed MIMIC-IV / full eICU restricted to MIT ORCD local open-weight servers), silent-mock refusal in `render-sbatch` & `run-h5b`, `run-arm --meta-out` provenance capture (commit SHAs, settings fingerprint, container digest), and `check-export` PHI/ID gate.
- **Companion library prototypes (tested Python APIs in `mcharness`, not yet wired inside `judgemaxxing`'s internal runner loop):**
  - `mcharness.renderer.InjectionSafeRenderer`, `mcharness.protocols` micro-protocols, `mcharness.provenance.export_prime_rl_rollouts`, and exploratory `h7-explorations` hooks (currently aliased to `continual_referees.cli stage1-stream`).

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
