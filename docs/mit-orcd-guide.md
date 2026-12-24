# MIT IS&T & ORCD Engaging Cluster Guide for `mcharness`

With the shared NVIDIA (Brev) GPU grant ending **December 31**, anyone with an **MIT email / Kerberos account** can run all `judgemaxxing` arms for free on the **MIT ORCD Engaging** cluster (`L40S`, `H100`, `H200`, `A100`, plus lab-hosted `B200`).

All links and limits below are verified directly against official **MIT ORCD** and **MIT IS&T** documentation.

---

## 1. Free Account Provisioning (MIT Email / Kerberos)

1. **MIT Identity & 2FA (MIT IS&T):** Confirm your active [MIT Kerberos](https://ist.mit.edu/kerberos) credentials and [MIT Duo](https://ist.mit.edu/duo) two-factor authentication.
2. **Auto-Provision Your Engaging Account:** Log in once to the [ORCD Open OnDemand Portal](https://orcd-ood.mit.edu) ([OnDemand login guide](https://orcd-docs.mit.edu/accessing-orcd/ondemand-login/)). Engaging automatically creates your account; wait **5–15 minutes** (rarely up to 1 hour) before submitting your first `sbatch` job ([Getting Started](https://orcd-docs.mit.edu/getting-started/)).
3. **SSH Login & Speed-Up Setup (Skip Repeated Duo Prompts):**
   - Configure SSH keys ([SSH setup](https://orcd-docs.mit.edu/accessing-orcd/ssh-setup/)) and [SSH Control Channels](https://orcd-docs.mit.edu/accessing-orcd/control-channels/) (`ControlMaster auto` / `ControlPersist`) so multiple terminals, VS Code, and `rsync` reuse one authenticated connection.
   - Logging into [ORCD OnDemand](https://orcd-ood.mit.edu) once per day satisfies Duo 2FA for ~24 hours, letting `ssh <KERB>@orcd-login.mit.edu` authenticate with SSH keys alone ([SSH login guide](https://orcd-docs.mit.edu/accessing-orcd/ssh-login/)).
4. **Group Storage Access:** Ask the lab PI / admin to add your Kerberos to the shared `/orcd/pool/006/lceli_shared` group ([Accessing Group Resources](https://orcd-docs.mit.edu/services/accessing-group-resources/)).

---

## 2. Official Public Partitions & Verified Limits

From [ORCD Scheduler Overview](https://orcd-docs.mit.edu/running-jobs/overview/) and [Available Resources](https://orcd-docs.mit.edu/running-jobs/available-resources/):

| Partition | Purpose | Public Hardware (Engaging) | Max Time | Base Resource Limit | Best `judgemaxxing` Arms |
|---|---|---|---:|---|---|
| `mit_quicktest` | Fast CPU smoke & tests | CPU-only | **15 min** | 48 cores | `stage1-leak-test` (Gate 0 structural check), `mcharness check-export` |
| `mit_normal` | Standard CPU jobs | 52 CPU nodes (376–1,510 GB RAM) | **12 hr** | 96 cores | `stage1-leak-test` (full MIMIC-IV scan), manifest/stats rebuilds |
| `mit_normal_gpu` | Non-preemptable GPU | **53× 4-L40S** (212 L40S, 44–48 GB) + **13× 8-H200** (104 H200, 140 GB) | **6 hr** | **2 GPUs, 32 cores** | `stage1-bridge`, `stage1-arm-a`, `stage2-arm-b`, `stage3-arm-e`, `h7-explorations` |
| `mit_preemptable` | Longer / 3–4 GPU jobs (may preempt; use `--requeue`) | CPU + `A100`, `L40S`, `H100`, `H200` (+ idle lab GPUs) | **48 hr** | **4 GPUs, 1,024 cores** | `stage2-arm-c` (3× L40S, 8h), `stage3-arm-d`, `track2b-swarms`, `stage2-h6`, any arm when `mit_normal_gpu` hits `QOSMaxGRESPerUser` |

> **Important public-partition rule enforced by `mcharness`:** `mit_normal_gpu` caps public jobs at **≤ 2 GPUs and ≤ 6 hours**. Jobs needing **3–4 GPUs** (such as Arm C's `3× L40S`) or **> 6 hours** automatically target `mit_preemptable` with `#SBATCH --requeue` so `judgemaxxing`'s SHA-256 JSONL call cache resumes seamlessly if preempted.

---

## 3. Speed-Up Guidelines ([ORCD Best Practices](https://orcd-docs.mit.edu/running-jobs/best-practices/))

1. **Prefer `L40S` whenever `< 48 GB VRAM`:** Engaging has **212 public L40S GPUs** (53 nodes) vs. **104 H200 GPUs** (13 nodes), so `L40S` jobs start much faster. Reserve `H200` (140 GB) or lab `B200` (180 GB) for `48–180 GB` models (`Qwen2.5-72B`, Arm D LoRA training, multi-tier H6 vLLM).
2. **Keep CPU requests at `4–8 cores per GPU`:** Slurm reserves 4 CPU cores per GPU (`6–8` is optimal for vLLM/PyTorch data loading; exceeding `15–16` cores/GPU stalls scheduling).
3. **Never run compute on login nodes (`orcd-login.mit.edu`):** Use `salloc -p mit_quicktest` / `sbatch` or inspect live capacity with:
   ```bash
   sinfo -p mit_normal,mit_normal_gpu,mit_preemptable -O Partition,Nodes,CPUs,Memory,Gres -e
   squeue -u "$USER"
   ```
4. **Exclude known problematic nodes on `mit_preemptable`:** `mcharness render-sbatch --preemptable` automatically adds `#SBATCH --exclude=node1700,node1801,node3801` and `#SBATCH --requeue`.
5. **Scale independent model/dataset sweeps with [Slurm Job Arrays](https://orcd-docs.mit.edu/running-jobs/job-arrays/)** and load containers via `module load apptainer` ([ORCD Apptainer Guide](https://orcd-docs.mit.edu/software/apptainer/), [PyTorch GPU Recipe](https://orcd-docs.mit.edu/recipes/torch-gpu/)).

---

## 4. Filesystems, Quotas & Data Security

From [ORCD Filesystems](https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/) and [ORCD Data Security](https://orcd-docs.mit.edu/data-security/):

| Storage Space | Path | Quota | File Limit | Backed Up? | Use in `mcharness` / `judgemaxxing` |
|---|---|---:|---:|---|---|
| **Home** (Flash) | `/home/<user>` | **200 GB** | 1M | Yes (snapshots) | Minimal config/SSH keys only — **never** write vLLM caches or `.venv` here |
| **User Pool** (Disk) | `~/orcd/pool` (`/orcd/pool/005/<user>`) | **1 TB** | 1M | No | Code checkouts, `.venv`, persistent SHA-256 call caches, ID-free JSON summaries |
| **PI Shared Pool** (Disk) | `/orcd/pool/006/lceli_shared` | **5 TB** | 1.5M | No | Mounted strictly **`:ro`** (shared open-weight checkpoints, `vllm-*.sif`, datasets) |
| **Scratch** (Flash) | `~/orcd/scratch` | **1 TB** | 1M | No *(purged after 6 mo inactivity)* | Fast I/O staging for active runs; use node-local `/tmp` for transient vLLM/Triton scratch |

- Check your live quota (updated every 30 min): `cat ~/orcd/.quota`.
- Transfer large datasets with Globus ([ORCD File Transfer](https://orcd-docs.mit.edu/filesystems-file-transfer/transferring-files/)).
- **Data security:** Per [ORCD Data Security](https://orcd-docs.mit.edu/data-security/), public ORCD systems are for low-risk / properly de-identified research data only — never store raw identified PHI, and always enforce `mcharness`'s `--net --network=none` zero-egress isolation and `mcharness check-export` before committing outputs. Questions: `orcd-help@mit.edu`.
