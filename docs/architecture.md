# `mcharness` Architecture

`mcharness` implements a **five-wall benchmark isolation architecture** built to wrap [`criticaldata/judgemaxxing`](https://github.com/criticaldata/judgemaxxing) and future [DOJO](https://github.com/criticaldata/dojo) clinical evaluations on both **MIT ORCD (SLURM + Apptainer)** and local/Docker workstations.

## Five Isolation Walls

```
┌───────────────────────────────────────────────────────────────────────────┐
│ HOST / SLURM NODE (trusted)                                               │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │ HostInterceptionProxy (mcharness.proxy, Unix domain socket)         │  │
│  │  1. Fail-closed DUA egress guard (DatasetTier: CREDENTIALED -> 0)   │  │
│  │  2. Per-turn hooks: stop / intercept / tool_gate / shadow_referee   │  │
│  │  3. Tamper-proof trace store (token_ids, top-k logprobs, experts)   │  │
│  └──────────────────────────▲──────────────────────────────────────────┘  │
│                             │ mounted /run/clinical-api.sock              │
│  ┌──────────────────────────┴──────────────────────────────────────────┐  │
│  │ OS / Container Sandbox (mcharness.sandbox)                          │  │
│  │  • MIT ORCD: apptainer exec --containall --cleanenv --net           │  │
│  │              --network=none --bind <pool>:<pool>:ro                 │  │
│  │  • Linux:    bwrap --unshare-all --unshare-net --ro-bind ...        │  │
│  │  • Docker:   docker run --rm --network none --read-only             │  │
│  │              --cap-drop ALL --security-opt no-new-privileges        │  │
│  │  • Stealth env scrub: strips MCHARNESS_*, REFEREE_*, INSPECT_*,     │  │
│  │    proxy vars, and API keys (protects Arm E blind runs)             │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
│                                                                           │
│  Provenance & Export Boundary (mcharness.provenance + inspect_bridge)     │
│  • Gate 0 verifier: charttime <= cutoff AND storetime <= cutoff           │
│  • Settings fingerprint (SHA-256) + WP05 context-locked replay cells      │
│  • PHI/ID export guard (blocks MIMIC/eICU IDs & raw note headers)         │
│  • Dual export: Inspect AI eval JSON + prime-rl rollout JSONL (Arm D RL)  │
└───────────────────────────────────────────────────────────────────────────┘
```

## Module Breakdown

| Module | Responsibility |
|---|---|
| `mcharness.config` | `DatasetTier` (`synthetic`, `open_access`, `credentialed`), `NetworkPolicy`, `IsolationProfile`, fail-closed `validate_endpoint()`, and deterministic `settings_fingerprint()`. |
| `mcharness.sandbox` | Command builders for Apptainer, Bubblewrap (`bwrap`), Docker, and isolated subprocesses, plus `scrub_environment()` and `detect_stealth_tells()` for Arm E. |
| `mcharness.proxy` | Host-side `HostInterceptionProxy` over Unix domain sockets (modeled on `PrimeIntellect-ai/verifiers` Fig. 8). |
| `mcharness.renderer` | Append-only token-ID `InjectionSafeRenderer` (`<|environment|>` / `<|return|>` control IDs 128000..128016) preventing clinical-note/tool-output spoofing and KV prefix breaks. |
| `mcharness.protocols` | ControlArena-style micro-protocols (`ShadowMonitorProtocol`, `PreActionGateProtocol`, `DeferToTrustedProtocol`, `BlindTieredSwarmProtocol`, `assert_blind_prompt_stealth`). |
| `mcharness.provenance` | Gate 0 no-future checker, SHA-256 `SHA256CallCache`, `ContextLockedReplayCell`, PHI/ID scanner (`write_id_free_json`), and `export_prime_rl_rollouts()`. |
| `mcharness.inspect_bridge` | Inspect AI / ControlArena sandbox spec builder and strictly ID-free Inspect-compatible `.eval` JSON exporter. |
| `mcharness.judgemaxxing` | Registry of all 10 `judgemaxxing` arm targets, command builders, ORCD SLURM `.sbatch` generator, and isolated execution wrapper. |

## MIT ORCD Operational Notes

- ORCD compute nodes load Apptainer via `module load apptainer` and bind `/orcd/pool/006/lceli_shared` strictly `:ro`.
- The default shared container image in `judgemaxxing/scripts/_orcd_vllm.sh` is `vllm-0.10.2.sif`. Serving newer models that require `vLLM >= 0.37.0` (such as `PrimeIntellect/INTELLECT-4`) requires building and binding an updated `.sif` image via `--vllm-sif` / `VLLM_SIF`.
- Zero writes are permitted to `$HOME` or `/orcd/pool/006/lceli_shared`; all caches, logs, and outputs stay under `WORK_DIR` (`/work` inside the container) and transient `/tmp` scratch is cleaned on exit.
