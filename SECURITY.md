# Security Policy & Threat Model

## Scope & Threat Model

`mcharness` isolates untrusted or evaluated LLM agents and benchmark workloads across five security boundaries:

1. **OS / Container Isolation (Wall 1):** Evaluated code runs inside rootless OS/container namespaces (`apptainer --containall --cleanenv --net --network=none`, `bwrap --unshare-all --unshare-net --clearenv`, or `docker run --network none --read-only --cap-drop ALL --security-opt no-new-privileges`). On `DatasetTier.CREDENTIALED` cohorts (MIMIC-IV, full eICU, Healthcare InSilico), high-level execution entrypoints (`mcharness run`, `mcharness run-arm`, `McharnessInspectSandbox`) refuse unisolated `SUBPROCESS` execution and gate launches to institutional MIT ORCD compute nodes (`require_orcd_host_for_tier`).
2. **Fail-Closed DUA / Egress Enforcement (Wall 2):** `IsolationProfile.validate_endpoint()` blocks all external network egress on `CREDENTIALED` data and requires explicit `allow_remote_patient_data=True` + `NetworkPolicy.ALLOWLIST` for `OPEN_ACCESS` data. The host-side HTTP upstream opener ignores ambient `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` environment variables, refuses all HTTP `3xx` redirects, restricts schemes to `http`/`https`, rejects embedded URL credentials/control characters, and caps upstream response sizes.
3. **Tamper-Proof Host Interception & Telemetry (Wall 3):** `HostInterceptionProxy` runs outside the container and communicates across a mounted Unix domain socket (`0600` owner-only via atomic `umask` binding inside a `0700` `mktemp -d` directory). Host proxy traces, logs, and `MCHARNESS_PYTHON` live outside container-writable bind mounts (`HOST_PROXY_DIR` / `MCHARNESS_DIR`) so sandboxed code cannot read `shadow_flags`/`routed_experts`, tamper with traces, or achieve container-to-host code execution on SLURM requeue.
4. **Prompt-Injection & Observer-Stealth Isolation (Wall 4):** Environment variables matching `STEALTH_FORBIDDEN_ENV_PREFIXES` and proxy env keys are stripped; `--render-safe` neutralizes spoofed structural control tokens across string and multimodal list-typed `content` payloads, `msg["name"]`, and all roles while enforcing append-only session prefixes.
5. **Fail-Closed Export Gate (Wall 5):** `mcharness check-export` (`scan_export_file`) rejects duplicate JSON keys, non-standard JSON constants (`NaN`/`Infinity`), forbidden PHI keys, clinical identifiers or raw note headers in either JSON keys or values, and per-patient `cells`/`outcomes`/`case_id`/traces on credentialed cohorts.

## Residual Deployment Assumptions

- **Shared HPC multi-user nodes:** Always use `--unix-socket` (default in `render-sbatch --with-proxy` and container `run`/`run-arm`) rather than loopback TCP (`127.0.0.1`) for `CREDENTIALED` proxy sessions, since loopback TCP ports do not enforce OS UID permissions; if TCP is required, pass `client_auth_token`.
- **Container `ALLOWLIST` without `--with-proxy`:** Standalone `build_sandbox_command(..., proxy_socket=None)` under `NetworkPolicy.ALLOWLIST` shares the network namespace and relies on host firewall rules. Use `--with-proxy` to enforce `--network=none` / `--unshare-net` inside the container while routing allowlisted calls through `HostInterceptionProxy`.
- **ORCD host check:** `require_orcd_host_for_tier()` checks hostname pattern (`node\d{4}(-c\d+)?`) and `/orcd/pool` existence to prevent accidental off-cluster launches; it is a guardrail against operator error, not an attestation mechanism against a privileged local adversary.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities. Instead, report vulnerabilities privately via GitHub Security Advisories for `criticaldata/mcharness` or contact the MIT Critical Data maintainers directly. Include a minimal reproduction, affected file/lines, and the crossed trust boundary.
