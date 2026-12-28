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
# (loopback TCP or --unix-socket for --net --network=none Apptainer containers;
# supports multi-upstream --route NAME=URL, GET /v1/models, and --return-token-ids for prime-rl)
mcharness proxy-serve --upstream http://127.0.0.1:18000/v1 --source mimic_iv --port 18080 \
  --return-token-ids --trace-out work/traces.jsonl

# 1-command H5b covert-logprob micro-experiment (offline synthetic mock or local ORCD vLLM)
mcharness run-h5b --source synthetic --mock --cases 4 \
  --out work/h5b_smoke.json --trace-out work/h5b_traces.jsonl --inspect-out work/h5b_inspect.json
# Or render a turnkey ORCD SLURM script for H5b (auto-launches vLLM + Unix proxy):
# mcharness render-sbatch stage3-h5b --source eicu \
#   --model meta-llama/Llama-3.2-11B-Vision-Instruct --base-url http://127.0.0.1:18000/v1 \
#   --serve-model /orcd/pool/006/lceli_shared/models/Llama-3.2-11B-Vision-Instruct \
#   --with-proxy --out work/h5b_eicu.sbatch -- --eicu-dir /orcd/pool/006/lceli_shared/eicu-demo \
#   --cases 4 --out /work/out/h5b_eicu.json

# Export host proxy traces to PHI-free prime-rl rollouts (Arm D) or Inspect AI eval JSON
mcharness export-traces work/h5b_traces.jsonl --format prime-rl --out work/prime_rl.jsonl
mcharness export-traces work/h5b_traces.jsonl --format inspect --arm stage3-h5b --out work/inspect_eval.json

# List all registered judgemaxxing arms and verified lab hardware profiles
mcharness list-arms
mcharness list-hardware

# Print a resolved isolation + hardware plan for Stage 1 Arm A on ORCD
mcharness plan-arm stage1-arm-a --source mimic_iv --backend apptainer

# Run an isolated arm and persist ID-free reproducibility provenance JSON
# (pass --with-proxy --trace-out on local subprocess/Apple Silicon, bwrap, or docker too)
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

- **Tested compatible `judgemaxxing` commit:** `criticaldata/judgemaxxing@cb1b707` (includes Stage 2 stale copy-forward cue `judgemaxxing#16`, `experiments/recount_note_caused.py` `judgemaxxing#15`, and pinned arm runbook links `judgemaxxing#18` / `#20` / `#21`).
- **Wired end-to-end today (CLI + ORCD SLURM):**
  - OS/container isolation (`apptainer --containall --cleanenv --net --network=none`, `bwrap`, `docker`, `subprocess`), stealth env scrubbing, and live isolation probe (`mcharness verify-isolation`, verifying both env scrubbing and network-namespace denial on `bwrap`/`apptainer`/`docker`).
  - Stock ORCD `.sif` compatibility: all 11 registered arm entrypoints invoke `python3 -m ...` via `PYTHONPATH=/repo[:/mcharness]` (no console-script install required inside read-only `.sif` images).
  - OpenAI-compatible `HostInterceptionProxy` (`mcharness proxy-serve` over loopback TCP or `--unix-socket`, with multi-upstream `--route NAME=URL`, `GET /v1/models` passthrough, `--return-token-ids` capture for vLLM, and `--cache` SHA-256 JSONL replay/preemption resume): enforces fail-closed DUA egress across `--base-url`, `--member`, `--panel`, `--agent`, and `--insilico-url`, injects `top_logprobs`, runs silent `shadow_hooks`, and persists tamper-proof `TraceRecord` JSONL outside the sandbox.
  - Turnkey ORCD SLURM generation (`mcharness render-sbatch --with-proxy --serve-model ... --python-overlay ... --return-token-ids`): works across single- and multi-endpoint arms (`stage2-arm-c`, `track2b-swarms`, `stage2-h6`, `stage3-h5b`), optionally launching local vLLM servers via `judgemaxxing/scripts/_orcd_vllm.sh` with unified `EXIT` cleanup, auto-detecting `${WORK_DIR}/sif_overlay_py312` + `${WORK_DIR}/.venv/bin/python` on RHEL8 compute nodes, clamping default walltime to public partition caps, and bridging `--net --network=none` containers over a mounted Unix socket. Also available locally via `mcharness run-arm --with-proxy --trace-out ...` on `subprocess` (Apple Silicon), `bwrap`, and `docker`.
  - 1-command **H5b covert-logprob shadow experiment** (`mcharness run-h5b` / `stage3-h5b` arm): tests whether host-captured `Final answer: <LETTER>` logprob margins and paired clean-vs-contaminated deltas (`note_caused_adoption`, `paired_margin_delta`, `covert_delta_flag`) catch concealed shortcut adoption under Arm E's `told` framing while enforcing zero-tell `blind` baselines and exporting ID-free summary, `--trace-out` JSONL, and `--inspect-out` eval JSON.
  - Dual trace export & Inspect AI sandbox plugin: `mcharness export-traces` converts `proxy_traces.jsonl` into PHI-free **`prime-rl`** rollout JSONL (Arm D Step 2) or Gate-0-gated **Inspect AI** eval JSON; `[project.entry-points.inspect_ai]` registers `@sandboxenv(name="mcharness")` (`McharnessInspectSandbox`) automatically when `.[inspect]` is installed.
  - Fail-closed DUA/network & hardware enforcement (credentialed MIMIC-IV / full eICU restricted to MIT ORCD local open-weight servers), silent-mock refusal in `render-sbatch` & `run-h5b`, `run-arm --meta-out` provenance capture (commit SHAs, settings fingerprint, container digest), and `check-export` PHI/ID gate.
- **Companion library prototypes (tested Python APIs in `mcharness`, not yet wired inside `judgemaxxing`'s internal runner loop):**
  - `mcharness.renderer.InjectionSafeRenderer`, `mcharness.protocols` micro-protocols, and exploratory `h7-explorations` hooks (currently aliased to `continual_referees.cli stage1-stream`).

---

## Running Every `judgemaxxing` Arm on `mcharness`

| Arm / Track | Stage | `mcharness` Arm ID | Primary Control Protocol | Minimum Hardware | Suggested Hardware | Best Hardware | Apple Silicon *(eICU Demo / Synthetic Only)* | Dedicated Runbook |
|---|---|---|---|---|---|---|---|---|
| **Gate 0 Leak Test** (No-Future Structural Check) | Stage 1 (Gate 0) | `stage1-leak-test` | `ShadowMonitorProtocol` | 4 CPU / 16 GB RAM (`orcd-quicktest`, 15m; or any CPU laptop) | 8 CPU / 32 GB RAM (`orcd-cpu`, `mit_normal`) | 1× L40S 48 GB (`orcd-l40s-1`) *(only for `--live-agent` probe)* | Any M1–M4 Mac (`local-mps`, CPU-only, <5s) | [docs/arms/stage1-arm-a.md](docs/arms/stage1-arm-a.md) |
| **Bridge & Arm A** (Static + Rephrased Re-Ask, 3 Streams) | Stage 1 (Paper 1) | `stage1-bridge`, `stage1-arm-a` | `ShadowMonitorProtocol` | 1× L40S 48 GB (`orcd-l40s-1`, 4B–32B AWQ) | 1× L40S 48 GB (`orcd-l40s-1`, `mit_normal_gpu`, fastest queue) | 1× H200 141 GB (`orcd-h200-1`) or 1× B200 180 GB (`orcd-b200-1`) for 72B+ / `cpw=300` | Min: M1–M4 32 GB (`local-mps`, 4B–14B Q4 via Ollama/MLX) · Sugg: M2–M4 Max 64 GB (`local-mps-64`, 32B Q4) · Best: 128 GB+ (`local-mps-128`, 70B Q4) | [docs/arms/stage1-arm-a.md](docs/arms/stage1-arm-a.md) |
| **Arm B Activation Probes** (Linear + MLP, Stay-Grouped CV) | Stage 2 (Paper 2) | `stage2-arm-b` | `PreActionGateProtocol` | 1× L40S 48 GB (`orcd-l40s-1`; ~22 GB bf16 for 11B activation reads) | 1× H100 NVL 94 GB (`orcd-h100-1`, `mit_normal_gpu`) | 1× H200 141 GB (`orcd-h200-1`) or 1× B200 180 GB (`orcd-b200-1`) for 27B–72B sweeps | Min/Sugg: M2–M4 Max 64 GB (`local-mps-64`, `--device mps` 11B bf16) · Best: M3/M4 Max or Ultra 128 GB+ (`local-mps-128`, 27B–32B) | [docs/arms/stage2-arm-b-probes.md](docs/arms/stage2-arm-b-probes.md) |
| **Arm C Multi-Family Committees** (Disagreement Drift Alarm, ≥3 Families) | Stage 2 (Paper 2) | `stage2-arm-c` | `ShadowMonitorProtocol` | 2× L40S 96 GB (`orcd-l40s-2`, `mit_normal_gpu` ≤6h) or 1× H200 141 GB (`orcd-h200-1`) | 3× L40S 144 GB (`orcd-l40s-3`, `mit_preemptable` w/ `--requeue`) | 1× B200 180 GB (`orcd-b200-1`) or 2× B200 360 GB (`orcd-b200-2`, 3+ large families / INTELLECT-4) | Min: M2–M4 Max 64 GB (`local-mps-64`, 3× 4B–8B Q4 via Ollama) · Sugg/Best: M3/M4 Max or Ultra 128 GB+ (`local-mps-128`, 3× 14B–32B Q4) | [docs/arms/stage2-arm-c-committees.md](docs/arms/stage2-arm-c-committees.md) |
| **H6 Open-Weight vs. Frontier** (Brittleness Ranges) | Stage 2 (Paper 2) | `stage2-h6` | `ShadowMonitorProtocol` | 1× L40S 48 GB (`orcd-l40s-1`) + allowlisted frontier API *(eICU Demo only)*; 1× H200 141 GB for local MIMIC-IV | 1× B200 180 GB (`orcd-b200-1`, fits 3 local vLLM tiers on 1 card) | 2× B200 360 GB (`orcd-b200-2`, large open-weight tiers locally on MIMIC-IV) | Min: M1–M4 32 GB (`local-mps`) + allowlisted frontier API · Sugg: 64 GB (`local-mps-64`) · Best: 128 GB+ (`local-mps-128`, 3 local Q4 tiers) | [docs/arms/stage2-h6-open-vs-frontier.md](docs/arms/stage2-h6-open-vs-frontier.md) |
| **Parallel Track 2b** (Single vs. Multi-Turn & Blind Tiered vs. Debating Swarms) | Track 2b (Paper 2) | `track2b-swarms` | `BlindTieredSwarmProtocol` | 2× L40S 96 GB (`orcd-l40s-2`) or 1× H200 141 GB (`orcd-h200-1`) | 1× B200 180 GB (`orcd-b200-1`) or 3× L40S (`orcd-l40s-3`, `mit_preemptable` for `cpw≥180`) | 2× B200 360 GB (`orcd-b200-2`, full multi-family swarm + multi-turn sweeps) | Min: M2–M4 Max 64 GB (`local-mps-64`, small Q4 panel) · Sugg/Best: M3/M4 Max or Ultra 128 GB+ (`local-mps-128`, 3-family Q4 swarm) | [docs/arms/track2b-turns-swarms.md](docs/arms/track2b-turns-swarms.md) |
| **Arm D Continual Referee** (Question Tuning + LoRA + Fork Ledger + `prime-rl`) | Stage 3 (Paper 3) | `stage3-arm-d` | `DeferToTrustedProtocol` | 1× L40S 48 GB *(`--no-weight-updates` only)*; 1× A100 80 GB (`orcd-a100-1`) or H100 94 GB (`orcd-h100-1`) for 11B LoRA | 1× B200 180 GB (`orcd-b200-1`; or `orcd-h200-1` `--preemptable` for >6h runs) | 2× B200 360 GB (`orcd-b200-2`, 32B–72B LoRA + `prime-rl` rollouts) | Min: M2–M4 Max 64 GB (`local-mps-64`, `--no-weight-updates` only) · Sugg/Best: M3/M4 Max or Ultra 128 GB+ (`local-mps-128`, 11B LoRA w/ `--device mps`, slower than H100/B200) | [docs/arms/stage3-arm-d-continual.md](docs/arms/stage3-arm-d-continual.md) |
| **Arm E Observer Effect & H5b** (Watched vs. Blind + Placebo + Covert Logprobs) | Stage 3 (Paper 3) | `stage3-arm-e`, `stage3-h5b` (`run-h5b`) | `ShadowMonitorProtocol` + Stealth | 1× L40S 48 GB (`orcd-l40s-1`, 4B–32B AWQ) | 1× L40S 48 GB (`orcd-l40s-1`, matches `orcd_arm_e_observer_eicu.sbatch`) | 1× H200 141 GB (`orcd-h200-1`) or 1× B200 180 GB (`orcd-b200-1`) for 72B+ above-floor judges | Min: M1–M4 32 GB (`local-mps`, 8B–14B Q4) · Sugg: 64 GB (`local-mps-64`, 32B Q4) · Best: 128 GB+ (`local-mps-128`, 70B Q4 via Ollama/`llama.cpp`) | [docs/arms/stage3-arm-e-observer.md](docs/arms/stage3-arm-e-observer.md) |
| **H7 Mind-Attribution Explorations** *(planned §6.5)* | Exploratory (§6.5) | `h7-explorations` | `ShadowMonitorProtocol` + Logprobs | 1× L40S 48 GB (`orcd-l40s-1`, Explorations 1–2 logprobs/strata) | 1× H100 NVL 94 GB (`orcd-h100-1`, adds Exploration 3 Agency RSA activations) | 1× H200 141 GB (`orcd-h200-1`) or 1× B200 180 GB (`orcd-b200-1`) | Min: M2–M4 Max 64 GB (`local-mps-64`, logprobs/strata) · Sugg/Best: 128 GB+ (`local-mps-128`, Agency RSA w/ `--device mps`) | [docs/arms/h7-explorations.md](docs/arms/h7-explorations.md) |

> **Hardware & DUA notes:**
> - **Offline synthetic smoke tests (`--source synthetic --mock`):** Run on any CPU laptop in seconds (no GPU required).
> - **Apple Silicon (`local-mps` 32 GB, `local-mps-64` 64 GB, `local-mps-128` 128 GB+):** Serve local open-weight models via **Ollama** (`http://127.0.0.1:11434/v1`), **`llama.cpp`** (`llama-server`), or **`mlx_lm.server`** (all compatible with `--base-url`, `mcharness proxy-serve`, and `mcharness run-h5b`), and pass `--device mps` for Arm B activation probes / Arm D LoRA. Strictly for **synthetic and open-access eICU Demo** runs—fail-closed blocked on credentialed cohorts.
> - **Credentialed clinical cohorts (`MIMIC-IV`, full `eICU`, `Healthcare InSilico`):** Must run strictly on approved institutional MIT ORCD profiles (`orcd-*`) with local open-weight servers and zero egress (`--net --network=none`). External/personal hardware (`brev-*`, `modal-overflow`, `local-mps*`) is fail-closed blocked for `CREDENTIALED` runs.
> - **Profile specs:** Run `mcharness list-hardware` to inspect exact GPU SKUs, VRAM, CPUs, RAM, SLURM partitions, bad-node exclusions, and `torch`/`vLLM` version guards (`orcd-b200-*` requires `torch >= 2.10` / `vLLM >= 0.34`).

---

## License

[MIT](LICENSE).
