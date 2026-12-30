"""Tests for mcharness.cli (all subcommands end-to-end)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from mcharness.cli import main


def test_cli_help_version_list_and_verify(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "mcharness" in capsys.readouterr().out

    assert main(["version"]) == 0
    assert "mcharness 0.1.0" in capsys.readouterr().out

    assert main(["list-arms"]) == 0
    arms = json.loads(capsys.readouterr().out)
    assert len(arms) == 11

    assert main(["list-hardware"]) == 0
    hw_list = json.loads(capsys.readouterr().out)
    assert any(h["profile_id"] == "orcd-b200-1" for h in hw_list)

    assert main(["list-backends"]) == 0
    avail = json.loads(capsys.readouterr().out)
    assert avail["subprocess"] is True

    assert main(["verify-isolation", "--backend", "subprocess"]) == 0
    probe = json.loads(capsys.readouterr().out)
    assert probe["passed"] is True
    assert probe["leaked_tells"] == []
    assert probe["isolation_level"] == "env_scrub_only"


def test_cli_plan_arm_and_render_sbatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            [
                "plan-arm",
                "stage1-arm-a",
                "--source",
                "mimic_iv",
                "--backend",
                "apptainer",
                "--",
                "--cases-per-window",
                "300",
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["isolation_profile"]["dataset_tier"] == "credentialed"
    assert "--network=none" in plan["sandbox_argv"]
    assert plan["inner_command"][-2:] == ["--cases-per-window", "300"]

    # Changing extra_args must change plan-arm settings_fingerprint.
    assert (
        main(
            [
                "plan-arm",
                "stage1-arm-a",
                "--source",
                "mimic_iv",
                "--backend",
                "apptainer",
                "--",
                "--cases-per-window",
                "64",
            ]
        )
        == 0
    )
    plan2 = json.loads(capsys.readouterr().out)
    assert plan2["settings_fingerprint"] != plan["settings_fingerprint"]

    assert (
        main(
            [
                "render-sbatch",
                "stage3-arm-e",
                "--source",
                "eicu",
                "--model",
                "Qwen/Qwen2.5-32B-Instruct-AWQ",
                "--base-url",
                "http://127.0.0.1:18000/v1",
            ]
        )
        == 0
    )
    sbatch_stdout = capsys.readouterr().out
    assert "#SBATCH --job-name=mcharness-stage3-arm-e" in sbatch_stdout
    assert "--model Qwen/Qwen2.5-32B-Instruct-AWQ" in sbatch_stdout

    out_file = tmp_path / "arm_d.sbatch"
    assert (
        main(
            [
                "render-sbatch",
                "stage3-arm-d",
                "--source",
                "eicu",
                "--model",
                "meta-llama/Llama-3.2-11B-Vision-Instruct",
                "--base-url",
                "http://127.0.0.1:18000/v1",
                "--out",
                str(out_file),
            ]
        )
        == 0
    )
    assert out_file.is_file()
    assert "Wrote" in capsys.readouterr().out


def test_cli_check_export_and_run_arm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_json = tmp_path / "clean.json"
    clean_json.write_text(json.dumps({"recall": 0.8}), encoding="utf-8")
    assert main(["check-export", str(clean_json)]) == 0
    assert "PASS" in capsys.readouterr().out

    dirty_json = tmp_path / "dirty.json"
    dirty_json.write_text(json.dumps({"subject_id": 42}), encoding="utf-8")
    assert main(["check-export", str(dirty_json)]) == 1
    assert "FAIL" in capsys.readouterr().err

    clean_jsonl = tmp_path / "traces.jsonl"
    clean_jsonl.write_text('{"status": "ok"}\n{"status": "ok"}\n', encoding="utf-8")
    assert main(["check-export", str(clean_jsonl)]) == 0
    assert "PASS" in capsys.readouterr().out

    bad_jsonl = tmp_path / "broken.jsonl"
    bad_jsonl.write_text('{"ok": 1}\n{bad\n', encoding="utf-8")
    assert main(["check-export", str(bad_jsonl)]) == 1
    assert "invalid_json" in capsys.readouterr().err

    # Run a fast mocked command via run-arm to verify stdout/stderr plumbing.
    monkeypatch.setattr(
        "mcharness.judgemaxxing.build_arm_command",
        lambda *a, **kw: [
            sys.executable,
            "-c",
            "import sys; print('hi'); print('warn', file=sys.stderr)",
        ],
    )
    meta_file = tmp_path / "run_meta.json"
    rc = main(
        [
            "run-arm",
            "stage1-leak-test",
            "--source",
            "synthetic",
            "--backend",
            "subprocess",
            "--meta-out",
            str(meta_file),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "hi" in captured.out and "warn" in captured.err
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["arm_id"] == "stage1-leak-test"
    assert meta["returncode"] == 0
    assert meta["tested_judgemaxxing_sha"]

    # verify-isolation returns exit code 1 when probe fails (missing backend binary).
    monkeypatch.setattr("mcharness.sandbox.backend_available", lambda _b: False)
    assert main(["verify-isolation", "--backend", "apptainer"]) == 1
    failed_probe = json.loads(capsys.readouterr().out)
    assert failed_probe["passed"] is False

    # proxy-serve --check-only validates local MIMIC upstream and blocks remote egress.
    assert (
        main(
            [
                "proxy-serve",
                "--upstream",
                "http://127.0.0.1:18000/v1",
                "--source",
                "mimic_iv",
                "--check-only",
            ]
        )
        == 0
    )
    proxy_cfg = json.loads(capsys.readouterr().out)
    assert proxy_cfg["dataset_tier"] == "credentialed"
    assert proxy_cfg["client_auth_required"] is True
    assert (
        main(
            [
                "proxy-serve",
                "--upstream",
                "http://127.0.0.1:18000/v1",
                "--source",
                "mimic_iv",
                "--unix-socket",
                str(tmp_path / "p.sock"),
                "--route",
                "u1=http://127.0.0.1:18001/v1",
                "--return-token-ids",
                "--cache",
                str(tmp_path / "proxy_cache.jsonl"),
                "--check-only",
            ]
        )
        == 0
    )
    unix_cfg = json.loads(capsys.readouterr().out)
    assert unix_cfg["listen"].startswith("unix://")
    assert unix_cfg["client_auth_required"] is False
    assert unix_cfg["routes"] == {"u1": "http://127.0.0.1:18001/v1"}
    assert unix_cfg["return_token_ids"] is True
    assert unix_cfg["cache"].endswith("proxy_cache.jsonl")

    with pytest.raises(ValueError, match="Invalid --route"):
        main(
            [
                "proxy-serve",
                "--upstream",
                "http://127.0.0.1:18000/v1",
                "--route",
                "malformed",
                "--check-only",
            ]
        )
    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        main(
            [
                "proxy-serve",
                "--upstream",
                "http://127.0.0.1:18000/v1",
                "--route",
                "u1=https://api.openai.com/v1",
                "--source",
                "mimic_iv",
                "--check-only",
            ]
        )

    h5b_out = tmp_path / "h5b.json"
    h5b_trace = tmp_path / "h5b_traces.jsonl"
    h5b_inspect = tmp_path / "h5b_inspect.json"
    assert (
        main(
            [
                "run-h5b",
                "--source",
                "synthetic",
                "--mock",
                "--cases",
                "2",
                "--out",
                str(h5b_out),
                "--trace-out",
                str(h5b_trace),
                "--inspect-out",
                str(h5b_inspect),
            ]
        )
        == 0
    )
    h5b_doc = json.loads(capsys.readouterr().out)
    assert h5b_doc["n_twins"] == 2 and h5b_out.is_file()
    assert h5b_trace.is_file() and h5b_inspect.is_file()

    # export-traces converts host trace JSONL into prime-rl JSONL and Inspect eval JSON.
    first_sid = json.loads(h5b_trace.read_text(encoding="utf-8").splitlines()[0])["session_id"]
    rewards_json = tmp_path / "rewards.json"
    rewards_json.write_text(json.dumps({first_sid: 1.0}), encoding="utf-8")
    rl_out = tmp_path / "exported_rl.jsonl"
    assert (
        main(
            [
                "export-traces",
                str(h5b_trace),
                "--format",
                "prime-rl",
                "--rewards",
                str(rewards_json),
                "--out",
                str(rl_out),
            ]
        )
        == 0
    )
    assert "Exported prime-rl" in capsys.readouterr().out
    rl_rows = [json.loads(ln) for ln in rl_out.read_text(encoding="utf-8").splitlines()]
    assert len(rl_rows) == 12
    assert any(r["reward"] == 1.0 for r in rl_rows)

    bad_rewards = tmp_path / "bad_rewards.json"
    bad_rewards.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="must map session_id"):
        main(
            [
                "export-traces",
                str(h5b_trace),
                "--format",
                "prime-rl",
                "--rewards",
                str(bad_rewards),
                "--out",
                str(tmp_path / "x.jsonl"),
            ]
        )

    inspect_syn_out = tmp_path / "exported_inspect_syn.json"
    assert (
        main(
            [
                "export-traces",
                str(h5b_trace),
                "--format",
                "inspect",
                "--arm",
                "stage3-h5b",
                "--source",
                "synthetic",
                "--out",
                str(inspect_syn_out),
            ]
        )
        == 0
    )
    assert "Exported Inspect AI" in capsys.readouterr().out
    assert json.loads(inspect_syn_out.read_text(encoding="utf-8"))["summary"]["trace_count"] == 12

    # Clinical Inspect export requires --gate0-json and fails closed if Gate 0 did not pass.
    with pytest.raises(ValueError, match="require --gate0-json"):
        main(
            [
                "export-traces",
                str(h5b_trace),
                "--format",
                "inspect",
                "--source",
                "mimic_iv",
                "--out",
                str(tmp_path / "blocked_inspect.json"),
            ]
        )
    gate0_ok = tmp_path / "gate0_ok.json"
    gate0_ok.write_text(
        json.dumps({"passed": True, "cutoff_minutes": 360.0, "checked_events": 12}),
        encoding="utf-8",
    )
    inspect_mimic_out = tmp_path / "exported_inspect_mimic.json"
    assert (
        main(
            [
                "export-traces",
                str(h5b_trace),
                "--format",
                "inspect",
                "--arm",
                "stage3-h5b",
                "--source",
                "mimic_iv",
                "--gate0-json",
                str(gate0_ok),
                "--out",
                str(inspect_mimic_out),
            ]
        )
        == 0
    )
    assert inspect_mimic_out.is_file()
    mimic_inspect_doc = json.loads(inspect_mimic_out.read_text(encoding="utf-8"))
    assert "outcomes" not in mimic_inspect_doc
    assert mimic_inspect_doc["outcomes_omitted_for_dua"] is True

    # Credentialed traces cannot be exported to prime-rl without --allow-credentialed-local,
    # nor laundered into Inspect logs under --source synthetic.
    cred_trace = tmp_path / "cred_traces.jsonl"
    cred_trace.write_text(
        json.dumps(
            {
                "session_id": "s-cred-1",
                "turn_index": 0,
                "kind": "model_call",
                "endpoint": "http://127.0.0.1:18000/v1",
                "status": "ok",
                "allowed": True,
                "completion_token_ids": [12, 13],
                "top_k_logprobs": [{"A": -0.1, "B": -2.4}],
                "dataset_tier": "credentialed",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Refused to export prime-rl rollout"):
        main(
            [
                "export-traces",
                str(cred_trace),
                "--format",
                "prime-rl",
                "--out",
                str(tmp_path / "blocked_cred_rl.jsonl"),
            ]
        )
    cred_rl_local = tmp_path / "local_cred_rl.jsonl"
    assert (
        main(
            [
                "export-traces",
                str(cred_trace),
                "--format",
                "prime-rl",
                "--allow-credentialed-local",
                "--out",
                str(cred_rl_local),
            ]
        )
        == 0
    )
    assert main(["check-export", str(cred_rl_local)]) == 1
    capsys.readouterr()

    with pytest.raises(ValueError, match="contains credentialed traces"):
        main(
            [
                "export-traces",
                str(cred_trace),
                "--format",
                "inspect",
                "--source",
                "synthetic",
                "--out",
                str(tmp_path / "laundered_inspect.json"),
            ]
        )

    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        main(
            [
                "proxy-serve",
                "--upstream",
                "https://api.openai.com/v1",
                "--source",
                "mimic_iv",
                "--check-only",
            ]
        )

    # proxy-serve --protocol / --render-safe check-only & run-h7 offline CLI smoke.
    assert (
        main(
            [
                "proxy-serve",
                "--upstream",
                "http://127.0.0.1:18000/v1",
                "--source",
                "eicu",
                "--protocol",
                "blind-stealth",
                "--render-safe",
                "--cache-tag",
                "q4km",
                "--check-only",
            ]
        )
        == 0
    )
    proto_cfg = json.loads(capsys.readouterr().out)
    assert (
        proto_cfg["protocol"] == "blind-stealth"
        and proto_cfg["render_safe"] is True
        and proto_cfg["cache_tag"] == "q4km"
    )

    h7_out = tmp_path / "cli_h7.json"
    h7_trace = tmp_path / "cli_h7_traces.jsonl"
    h7_cache = tmp_path / "cli_h7_cache.jsonl"
    assert (
        main(
            [
                "run-h7",
                "--source",
                "synthetic",
                "--mock",
                "--cases",
                "4",
                "--out",
                str(h7_out),
                "--trace-out",
                str(h7_trace),
                "--cache",
                str(h7_cache),
                "--cache-tag",
                "build-a",
            ]
        )
        == 0
    )
    h7_doc = json.loads(capsys.readouterr().out)
    assert h7_doc["experiment"] == "h7_explorations_1_and_2"
    assert h7_doc["cache_misses"] == 8 and h7_doc["cache_hits"] == 0
    assert (
        main(
            [
                "run-h7",
                "--source",
                "synthetic",
                "--mock",
                "--cases",
                "4",
                "--cache",
                str(h7_cache),
                "--cache-tag",
                "build-b",
            ]
        )
        == 0
    )
    h7_doc_b = json.loads(capsys.readouterr().out)
    assert h7_doc_b["cache_misses"] == 8 and h7_doc_b["cache_hits"] == 0
    assert h7_out.is_file() and h7_trace.is_file()
    assert main(["check-export", str(h7_out)]) == 0
    capsys.readouterr()
