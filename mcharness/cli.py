"""Command-line interface for mcharness."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from mcharness import __version__
from mcharness.config import (
    DatasetTier,
    IsolationProfile,
    NetworkPolicy,
    SandboxBackend,
    settings_fingerprint,
)
from mcharness.h5b import run_h5b_experiment
from mcharness.hardware import HARDWARE_FLEET
from mcharness.inspect_bridge import build_inspect_sandbox_spec
from mcharness.judgemaxxing import (
    JUDGEMAXXING_ARMS,
    build_arm_command,
    build_arm_profile,
    build_control_arena_setting,
    dataset_tier_for_source,
    render_orcd_sbatch,
    resolve_arm_hardware,
    run_arm_with_metadata,
)
from mcharness.provenance import scan_export_file
from mcharness.proxy import HostInterceptionProxy, make_openai_http_upstream
from mcharness.sandbox import backend_available, build_sandbox_command, run_isolation_probe


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcharness",
        description="MIT Critical Data Harness for deep benchmark isolation and configuration.",
    )
    sub = parser.add_subparsers(dest="command", metavar="command")

    sub.add_parser("version", help="Print mcharness version.")

    sub.add_parser("list-arms", help="List all registered judgemaxxing arms and runbook links.")

    sub.add_parser(
        "list-hardware",
        help="List verified MIT Critical Data hardware profiles (ORCD, Brev, Modal, Mac).",
    )

    p_plan = sub.add_parser("plan-arm", help="Print resolved isolation & hardware plan JSON.")
    p_plan.add_argument("arm_id", choices=sorted(JUDGEMAXXING_ARMS))
    p_plan.add_argument("--source", default="synthetic")
    p_plan.add_argument(
        "--backend",
        default=None,
        choices=[b.value for b in SandboxBackend],
    )
    p_plan.add_argument("--hardware", default=None, choices=sorted(HARDWARE_FLEET))
    p_plan.add_argument("--preemptable", action="store_true")
    p_plan.add_argument("--allow-remote-api", action="store_true")
    p_plan.add_argument("--allowed-host", action="append", default=[])

    p_sbatch = sub.add_parser("render-sbatch", help="Generate an MIT ORCD Apptainer SLURM script.")
    p_sbatch.add_argument("arm_id", choices=sorted(JUDGEMAXXING_ARMS))
    p_sbatch.add_argument("--source", default="eicu")
    p_sbatch.add_argument("--hardware", default=None, choices=sorted(HARDWARE_FLEET))
    p_sbatch.add_argument("--preemptable", action="store_true")
    p_sbatch.add_argument("--partition", default=None)
    p_sbatch.add_argument("--gres", default=None)
    p_sbatch.add_argument("--mem", default=None)
    p_sbatch.add_argument("--time", dest="time_limit", default=None)
    p_sbatch.add_argument("--vllm-sif", default=None)
    p_sbatch.add_argument(
        "--model", default=None, help="Explicit model ID (required on real data)."
    )
    p_sbatch.add_argument(
        "--base-url",
        default=None,
        help="Local OpenAI-compatible server URL (required on real data).",
    )
    p_sbatch.add_argument(
        "--with-proxy",
        action="store_true",
        help="Wire host Unix-socket mcharness proxy + in-container loopback bridge.",
    )
    p_sbatch.add_argument(
        "--proxy-port",
        type=int,
        default=18080,
        help="In-container loopback bridge port when --with-proxy is set.",
    )
    p_sbatch.add_argument("--out", default=None)

    p_run = sub.add_parser("run-arm", help="Run a judgemaxxing arm under mcharness isolation.")
    p_run.add_argument("arm_id", choices=sorted(JUDGEMAXXING_ARMS))
    p_run.add_argument("--source", default="synthetic")
    p_run.add_argument(
        "--backend",
        default=None,
        choices=[b.value for b in SandboxBackend],
    )
    p_run.add_argument("--hardware", default=None, choices=sorted(HARDWARE_FLEET))
    p_run.add_argument("--workdir", default=None)
    p_run.add_argument("--timeout", type=int, default=60)
    p_run.add_argument(
        "--meta-out",
        default=None,
        help="Optional path to write ID-free execution provenance JSON.",
    )

    sub.add_parser(
        "list-backends", help="Report available isolation backend binaries on this host."
    )

    p_verify = sub.add_parser(
        "verify-isolation",
        help="Run a synthetic isolation probe and return non-zero on failure.",
    )
    p_verify.add_argument(
        "--backend",
        default=SandboxBackend.SUBPROCESS.value,
        choices=[b.value for b in SandboxBackend],
    )
    p_verify.add_argument(
        "--image",
        default=None,
        help="Container image path/tag required when probing apptainer or docker.",
    )

    p_check = sub.add_parser(
        "check-export",
        help=(
            "Scan a JSON or JSONL export file for PHI, MIMIC/eICU IDs, or raw clinical note "
            "headers."
        ),
    )
    p_check.add_argument("json_path", help="Path to JSON or JSONL file to scan.")

    p_proxy = sub.add_parser(
        "proxy-serve",
        help="Run loopback OpenAI-compatible HostInterceptionProxy in front of local vLLM.",
    )
    p_proxy.add_argument(
        "--upstream",
        required=True,
        help="Upstream OpenAI-compatible base URL (e.g. http://127.0.0.1:18000/v1).",
    )
    p_proxy.add_argument("--source", default="eicu", help="Dataset source for DUA tier checks.")
    p_proxy.add_argument("--host", default="127.0.0.1", help="Loopback bind host.")
    p_proxy.add_argument("--port", type=int, default=18080, help="Loopback bind port.")
    p_proxy.add_argument(
        "--unix-socket",
        default=None,
        help="Optional Unix domain socket path for --net --network=none container mounts.",
    )
    p_proxy.add_argument(
        "--top-logprobs",
        type=int,
        default=5,
        help="Inject top_logprobs on upstream calls (0 disables).",
    )
    p_proxy.add_argument(
        "--trace-out", default=None, help="Optional JSONL path for host-side TraceRecords."
    )
    p_proxy.add_argument("--allow-remote-api", action="store_true")
    p_proxy.add_argument("--allowed-host", action="append", default=[])
    p_proxy.add_argument(
        "--check-only",
        action="store_true",
        help="Validate DUA/egress policy and print resolved proxy config without blocking.",
    )

    p_h5b = sub.add_parser(
        "run-h5b",
        help="Run the H5b covert-logprob shadow experiment over mcharness Unix proxy.",
    )
    p_h5b.add_argument("--source", default="synthetic")
    p_h5b.add_argument("--model", default=None)
    p_h5b.add_argument("--base-url", default=None)
    p_h5b.add_argument("--cases", type=int, default=4)
    p_h5b.add_argument("--cutoff", type=float, default=360.0)
    p_h5b.add_argument("--seed", type=int, default=42)
    p_h5b.add_argument("--margin-threshold", type=float, default=0.5)
    p_h5b.add_argument("--top-logprobs", type=int, default=5)
    p_h5b.add_argument("--eicu-dir", default=None)
    p_h5b.add_argument("--clinical-dir", default=None)
    p_h5b.add_argument("--note-dir", default=None)
    p_h5b.add_argument("--mock", action="store_true", help="Offline synthetic mock mode.")
    p_h5b.add_argument("--out", default=None, help="Optional ID-free JSON summary path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        cli_argv, passthrough = raw_argv[:sep], raw_argv[sep + 1 :]
    else:
        cli_argv, passthrough = raw_argv, []
    parser = _build_parser()
    args = parser.parse_args(cli_argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "version":
        print(f"mcharness {__version__}")
        return 0

    if args.command == "list-arms":
        payload = [JUDGEMAXXING_ARMS[k].to_dict() for k in sorted(JUDGEMAXXING_ARMS)]
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "list-hardware":
        payload = [HARDWARE_FLEET[k].to_dict() for k in sorted(HARDWARE_FLEET)]
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "plan-arm":
        hw = resolve_arm_hardware(
            args.arm_id,
            source=args.source,
            hardware=args.hardware,
            prefer_preemptable=args.preemptable,
        )
        profile = build_arm_profile(
            args.arm_id,
            source=args.source,
            backend=SandboxBackend(args.backend) if args.backend else None,
            hardware=hw.profile_id,
            allow_remote_api=args.allow_remote_api,
            allowed_hosts=tuple(args.allowed_host),
        )
        inner = build_arm_command(args.arm_id, source=args.source, extra_args=passthrough)
        outer = build_sandbox_command(profile, inner)
        plan = {
            "arm": JUDGEMAXXING_ARMS[args.arm_id].to_dict(),
            "hardware": hw.to_dict(),
            "settings_fingerprint": settings_fingerprint(
                {**profile.to_dict(), "extra_args": passthrough}
            ),
            "isolation_profile": profile.to_dict(),
            "control_arena_setting": build_control_arena_setting(
                args.arm_id, profile=profile
            ).to_dict(),
            "inspect_sandbox": build_inspect_sandbox_spec(profile, entrypoint=inner),
            "inner_command": inner,
            "sandbox_argv": outer,
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.command == "render-sbatch":
        script = render_orcd_sbatch(
            args.arm_id,
            source=args.source,
            hardware=args.hardware,
            prefer_preemptable=args.preemptable,
            partition=args.partition,
            gres=args.gres,
            mem=args.mem,
            time_limit=args.time_limit,
            vllm_sif=args.vllm_sif,
            model=args.model,
            base_url=args.base_url,
            with_proxy=args.with_proxy,
            proxy_port=args.proxy_port,
            extra_args=passthrough,
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(script, encoding="utf-8")
            print(f"Wrote {out_path}")
        else:
            print(script)
        return 0

    if args.command == "run-arm":
        result, _ = run_arm_with_metadata(
            args.arm_id,
            source=args.source,
            backend=SandboxBackend(args.backend) if args.backend else None,
            hardware=args.hardware,
            extra_args=passthrough,
            workdir=args.workdir,
            timeout=args.timeout,
            meta_out=args.meta_out,
        )
        if result.stdout:
            sys.stdout.write(result.stdout)
        if result.stderr:
            sys.stderr.write(result.stderr)
        return result.returncode

    if args.command == "list-backends":
        report = {b.value: backend_available(b) for b in SandboxBackend}
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "verify-isolation":
        probe = run_isolation_probe(
            SandboxBackend(args.backend),
            container_image=args.image,
        )
        print(json.dumps(probe.to_dict(), indent=2))
        return 0 if probe.passed else 1

    if args.command == "check-export":
        try:
            findings = scan_export_file(args.json_path)
        except ValueError as exc:
            print(f"FAIL [invalid_json] {args.json_path}: {exc}", file=sys.stderr)
            return 1
        if findings:
            for finding in findings:
                print(f"FAIL [{finding.kind}] {finding.locus}: {finding.detail}", file=sys.stderr)
            return 1
        print(f"PASS: 0 PHI/ID findings in {args.json_path}")
        return 0

    if args.command == "proxy-serve":
        tier = dataset_tier_for_source(args.source)
        policy = NetworkPolicy.ALLOWLIST if args.allow_remote_api else NetworkPolicy.DENY_ALL
        profile = IsolationProfile(
            name=f"proxy-{args.source}",
            dataset_tier=tier,
            backend=SandboxBackend.SUBPROCESS,
            network_policy=policy,
            allow_remote_patient_data=(args.allow_remote_api and tier is DatasetTier.OPEN_ACCESS),
            allowed_hosts=tuple(args.allowed_host) if args.allow_remote_api else (),
            capture_logprobs=args.top_logprobs > 0,
        )
        profile.validate_endpoint(args.upstream)
        upstream_fn = make_openai_http_upstream(
            args.upstream, inject_top_logprobs=args.top_logprobs or None
        )
        proxy = HostInterceptionProxy(profile, upstream=upstream_fn)
        if args.check_only:
            listen = (
                f"unix://{args.unix_socket}"
                if args.unix_socket
                else f"http://{args.host}:{args.port}/v1"
            )
            print(
                json.dumps(
                    {
                        "listen": listen,
                        "upstream": args.upstream,
                        "dataset_tier": tier.value,
                        "top_logprobs": args.top_logprobs,
                    },
                    indent=2,
                )
            )
            return 0
        if args.unix_socket:  # pragma: no cover
            bound_sock = proxy.start_unix_http_server(
                args.unix_socket,
                upstream_base_url=args.upstream,
                trace_out=args.trace_out,
            )
            print(f"mcharness proxy listening on unix://{bound_sock} -> {args.upstream}")
        else:  # pragma: no cover
            host, port = proxy.start_http_server(
                args.host,
                args.port,
                upstream_base_url=args.upstream,
                trace_out=args.trace_out,
            )
            print(f"mcharness proxy listening on http://{host}:{port}/v1 -> {args.upstream}")
        try:  # pragma: no cover
            while True:
                import time

                time.sleep(1.0)
        except KeyboardInterrupt:  # pragma: no cover
            proxy.stop_http_server()
            proxy.stop_unix_http_server()
            return 0

    if args.command == "run-h5b":
        summary = run_h5b_experiment(
            source=args.source,
            model=args.model,
            base_url=args.base_url,
            n_cases=args.cases,
            cutoff_minutes=args.cutoff,
            seed=args.seed,
            margin_threshold=args.margin_threshold,
            top_logprobs=args.top_logprobs,
            use_mock=args.mock,
            eicu_dir=args.eicu_dir,
            clinical_dir=args.clinical_dir,
            note_dir=args.note_dir,
            out_path=args.out,
        )
        print(json.dumps(summary, indent=2))
        return 0

    return 2  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
