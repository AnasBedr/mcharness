"""Offline synthetic tests, discoverable by pytest and unittest."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from mcharness.compare_runs import compare_runs, exit_code, main


def metadata(**updates):
    base = {
        "arm_id": "stage1-arm-a",
        "source": "synthetic",
        "dataset_tier": "synthetic",
        "backend": "apptainer",
        "hardware_profile": "orcd-l40s-1",
        "settings_fingerprint": "a" * 64,
        "mcharness_sha": "123abcd",
        "target_repo_sha": "123dcba",
        "tested_judgemaxxing_sha": "abcdef0",
        "container_image": "synthetic.sif",
        "container_digest": "sha256:" + "b" * 64,
        "returncode": 0,
        "duration_seconds": 1.0,
        "stealth_tells_found": [],
    }
    return {**base, **updates}


class TestCompareRuns(unittest.TestCase):
    def check_status(self, left, right, field, status):
        report = compare_runs(left, right)
        self.assertEqual(report["checks"][field]["status"], status)
        return report

    def test_recorded_match_and_duration_not_compared(self):
        report = compare_runs(metadata(), metadata(duration_seconds=9.0))
        self.assertEqual(report["comparison"], "recorded_match")
        self.assertEqual(exit_code(report), 0)

    def test_different_field_and_digest(self):
        for field, value in (
            ("arm_id", "stage2-arm-c"),
            ("source", "eicu"),
            ("dataset_tier", "open_access"),
            ("backend", "docker"),
            ("hardware_profile", "other"),
            ("settings_fingerprint", "c" * 64),
            ("mcharness_sha", "123dcbb"),
            ("target_repo_sha", "123dcbb"),
            ("tested_judgemaxxing_sha", "abcdef1"),
            ("container_image", "other.sif"),
            ("container_digest", "sha256:" + "d" * 64),
        ):
            with self.subTest(field=field):
                report = self.check_status(
                    metadata(), metadata(**{field: value}), field, "different"
                )
                self.assertEqual(exit_code(report), 1)

    def test_unknown_missing_and_invalid_fields(self):
        for field, value in (
            ("source", "unknown"),
            ("arm_id", 123),
            ("hardware_profile", ""),
            ("dataset_tier", "bad"),
            ("backend", "remote"),
            ("backend", []),
            ("backend", {}),
            ("settings_fingerprint", "not-a-hash"),
            ("mcharness_sha", "unknown"),
            ("container_image", None),
            ("container_digest", None),
            ("container_digest", "sha256:short"),
        ):
            with self.subTest(field=field, value=value):
                report = self.check_status(
                    metadata(), metadata(**{field: value}), field, "indeterminate"
                )
                self.assertEqual(exit_code(report), 2)
        left = metadata()
        del left["source"]
        self.check_status(left, metadata(), "source", "indeterminate")

    def test_git_short_prefix_is_not_verified_identity(self):
        report = self.check_status(
            metadata(), metadata(mcharness_sha="123abcdef"), "mcharness_sha", "indeterminate"
        )
        self.assertEqual(exit_code(report), 2)
        self.assertEqual(
            exit_code(compare_runs(metadata(), metadata(mcharness_sha="123ABCD"))), 0
        )

    def test_identical_reference_hash_is_indeterminate(self):
        record = metadata(container_digest="sha256:ref:" + "b" * 64)
        report = self.check_status(record, record, "container_digest", "indeterminate")
        self.assertEqual(exit_code(report), 2)
        self.check_status(record, metadata(), "container_digest", "indeterminate")

    def test_no_container_requires_explicit_nulls(self):
        record = metadata(backend="subprocess", container_image=None, container_digest=None)
        report = self.check_status(record, record, "container_digest", "not_applicable")
        self.assertEqual(report["checks"]["container_image"]["status"], "not_applicable")
        self.assertEqual(exit_code(report), 0)
        self.check_status(record, metadata(), "container_image", "different")
        self.check_status(metadata(), record, "container_image", "different")
        incomplete = record.copy()
        del incomplete["container_digest"]
        self.check_status(record, incomplete, "container_digest", "indeterminate")
        bwrap = {**record, "backend": "bwrap"}
        self.check_status(bwrap, bwrap, "container_digest", "not_applicable")

    def test_generic_run_tested_judgemaxxing_sha_not_applicable(self):
        generic = metadata(tested_judgemaxxing_sha="n/a")
        report = self.check_status(generic, generic, "tested_judgemaxxing_sha", "not_applicable")
        self.assertEqual(report["comparison"], "recorded_match")
        self.assertEqual(exit_code(report), 0)
        generic_upper = metadata(tested_judgemaxxing_sha="N/A")
        self.check_status(generic, generic_upper, "tested_judgemaxxing_sha", "not_applicable")
        diff_lr = self.check_status(generic, metadata(), "tested_judgemaxxing_sha", "different")
        self.assertEqual(exit_code(diff_lr), 1)
        diff_rl = self.check_status(metadata(), generic, "tested_judgemaxxing_sha", "different")
        self.assertEqual(exit_code(diff_rl), 1)
        indet = self.check_status(
            generic,
            metadata(tested_judgemaxxing_sha="unknown"),
            "tested_judgemaxxing_sha",
            "indeterminate",
        )
        self.assertEqual(exit_code(indet), 2)

    def test_execution_failure_or_unknown_separate_from_metadata_comparison(self):
        for update in ({"returncode": 1}, {"stealth_tells_found": ["synthetic warning"]}):
            report = compare_runs(metadata(), metadata(**update))
            self.assertEqual(report["comparison"], "recorded_match")
            self.assertEqual(exit_code(report), 1)
        for update in (
            {"returncode": True}, {"returncode": None},
            {"stealth_tells_found": None}, {"stealth_tells_found": "invalid"},
            {"stealth_tells_found": [1]},
        ):
            self.assertEqual(exit_code(compare_runs(metadata(), metadata(**update))), 2)
        self.assertEqual(
            exit_code(compare_runs(metadata(source="different"), metadata(returncode=None))), 1
        )

    def test_no_input_values_in_report(self):
        marker = "private-synthetic-value"
        report = compare_runs(metadata(source=marker, extra=marker), metadata())
        self.assertNotIn(marker, json.dumps(report))

    def test_cli_valid_input(self):
        with tempfile.TemporaryDirectory() as directory:
            left = Path(directory) / "left.json"
            right = Path(directory) / "right.json"
            left.write_text(json.dumps(metadata()), encoding="utf-8")
            for changes, code in (({}, 0), ({"source": "eicu"}, 1), ({"source": None}, 2)):
                right.write_text(json.dumps(metadata(**changes)), encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(main([str(left), str(right)]), code)
                self.assertIn("checks", json.loads(out.getvalue()))

    def test_cli_rejects_ambiguous_or_invalid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            left = Path(directory) / "left.json"
            right = Path(directory) / "right.json"
            left.write_text(json.dumps(metadata()), encoding="utf-8")
            for raw in ("{", "[]", '{"source":"one","source":"two"}', '{"source":NaN}'):
                right.write_text(raw, encoding="utf-8")
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(main([str(left), str(right)]), 2)
                self.assertIn("valid metadata JSON", err.getvalue())
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(left), str(right) + ".missing"]), 2)
