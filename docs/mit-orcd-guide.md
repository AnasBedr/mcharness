# MIT ORCD Notes for `mcharness` (Deltas Only)

**Canonical MIT ORCD onboarding guide:** General MIT Kerberos/Duo setup, SSH access, Engaging partitions, GPU inventory, HuggingFace cache configuration, and filesystem quotas live in MIT Critical Data's central cheat sheet:

- [MIT Critical Data ORCD Computing Cheat Sheet (`criticaldata/mit`)](https://github.com/criticaldata/mit/blob/main/docs/onboarding/orcd-mit-access-computing/cheat-sheet-computing-mit-resources.md)

To avoid maintaining two parallel MIT ORCD guides that drift out of sync, this page only documents rules specific to **`mcharness`** and **`judgemaxxing`**.

## 1. Local Open-Weight Models Only for Credentialed Data

- **Credentialed clinical datasets (`mimic_iv`, `eicu_full`, `insilico`)** are strictly restricted to approved institutional **MIT ORCD** profiles (`allows_credentialed_data=True` on `mit_orcd` only; external cloud GPUs and personal laptops are hard-blocked).
- Credentialed runs must only talk to **local open-weight model servers** (`vLLM`, `llama.cpp`, `Ollama`, or local `transformers`) inside zero-egress containers (`--net --network=none`), never hosted cloud AI APIs.
- Only public open-access `eicu` (eICU-CRD Demo v2.0.1) may opt in to allowlisted frontier APIs (H6 only, via `--allow-remote-api` plus explicit `--allowed-host`).

## 2. Guardrails Enforced Automatically by `mcharness render-sbatch`

| Rule | Enforced Behavior |
|---|---|
| Public partition caps | `mit_quicktest` (`0` GPUs, `<= 15m`), `mit_normal` (`0` GPUs, `<= 12h`), `mit_normal_gpu` (`<= 2` GPUs, `<= 6h`), `mit_preemptable` (`<= 4` GPUs, `<= 48h` with `#SBATCH --requeue`) |
| Bad preemptable nodes | `--preemptable` automatically adds `#SBATCH --exclude=node1700,node1801,node3801` |
| Shared pool mounts | `/orcd/pool/006/lceli_shared` (weights, `.sif` containers, MIMIC-IV) is always mounted `:ro` |
| Apptainer on NFS hygiene | Unsets host `CC`/`CXX` and proxy vars, routes `PROMETHEUS_MULTIPROC_DIR` to node-local `/tmp`, binds `${REPO_DIR}` `:ro` with `PYTHONPATH=/repo`, and honors `${VLLM_SIF:-...}` overrides |
| Pre-commit export gate | Run `mcharness check-export <summary.json>` before committing any output |
