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
    assert len(arms) == 10

    assert main(["list-hardware"]) == 0
    hw_list = json.loads(capsys.readouterr().out)
    assert any(h["profile_id"] == "orcd-b200-1" for h in hw_list)

    assert main(["verify-isolation"]) == 0
    avail = json.loads(capsys.readouterr().out)
    assert avail["subprocess"] is True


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

    assert main(["render-sbatch", "stage3-arm-e", "--source", "eicu"]) == 0
    sbatch_stdout = capsys.readouterr().out
    assert "#SBATCH --job-name=mcharness-stage3-arm-e" in sbatch_stdout

    out_file = tmp_path / "arm_d.sbatch"
    assert main(["render-sbatch", "stage3-arm-d", "--source", "eicu", "--out", str(out_file)]) == 0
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

    # Run a fast mocked command via run-arm to verify stdout/stderr plumbing.
    monkeypatch.setattr(
        "mcharness.judgemaxxing.build_arm_command",
        lambda *a, **kw: [
            sys.executable,
            "-c",
            "import sys; print('hi'); print('warn', file=sys.stderr)",
        ],
    )
    rc = main(
        ["run-arm", "stage1-leak-test", "--source", "synthetic", "--backend", "subprocess"]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "hi" in captured.out and "warn" in captured.err
