"""Offline tests for aggregate trace reporting and its measurement limitations."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcharness.provenance import scan_for_phi_and_ids
from mcharness.proxy import TraceRecord
from mcharness.trace_summary import main, summarize_trace_file, summarize_traces


def row(**updates):
    base = TraceRecord(
        session_id="synthetic-session",
        turn_index=0,
        kind="model_call",
        endpoint="mock://offline",
        status="ok",
        allowed=True,
        latency_ms=10,
        prompt_token_ids=(1, 2, 3),
        completion_token_ids=(4, 5),
    ).to_dict()
    return {**base, **updates}


class TestTraceSummary(unittest.TestCase):
    def test_mixed_records_and_coverage(self):
        report = summarize_traces(
            iter(
                [
                    row(latency_ms=10),
                    row(latency_ms=30, completion_token_ids=[]),
                    row(latency_ms=0, prompt_token_ids=None),
                    row(status="blocked_gate", allowed=False, latency_ms=1),
                    row(status="error", allowed=False, latency_ms=2),
                    row(status="stopped", allowed=False, latency_ms=3),
                    row(status="blocked_egress", allowed=False, latency_ms=4),
                    row(status="future-status", allowed=True, latency_ms=5),
                    row(status="blocked_intercept", allowed=False, latency_ms=6),
                    row(kind="tool_call", latency_ms=10000),
                ]
            )
        )
        self.assertEqual(report["trace_records"], 10)
        self.assertEqual(report["model_call_records"], 9)
        self.assertEqual(report["non_model_records"], 1)
        self.assertEqual(
            report["model_status_counts"],
            {
                "ok": 3,
                "blocked_egress": 1,
                "blocked_gate": 1,
                "blocked_intercept": 1,
                "stopped": 1,
                "error": 1,
                "other": 1,
            },
        )
        self.assertEqual(report["confirmed_ok_fraction"], 3 / 9)
        self.assertEqual(
            report["model_latency"],
            {
                "eligible_records": 9,
                "measured_records": 8,
                "coverage": 8 / 9,
                "median_ms": 4.5,
                "p95_ms": 30,
            },
        )
        self.assertEqual(
            report["successful_model_latency"],
            {
                "eligible_records": 3,
                "measured_records": 2,
                "coverage": 2 / 3,
                "median_ms": 20,
                "p95_ms": 30,
            },
        )
        tokens = report["successful_model_token_capture"]
        self.assertEqual(
            tokens["prompt"],
            {
                "eligible_records": 3,
                "measured_records": 2,
                "coverage": 2 / 3,
                "observed_token_ids": 6,
            },
        )
        self.assertEqual(tokens["completion"]["observed_token_ids"], 4)
        self.assertEqual(tokens["paired_total"]["measured_records"], 1)
        self.assertEqual(tokens["paired_total"]["observed_token_ids"], 5)

    def test_empty_no_model_and_missing_measurements(self):
        for rows in ([], [row(kind="chart_request")]):
            report = summarize_traces(rows)
            self.assertIsNone(report["confirmed_ok_fraction"])
            self.assertIsNone(report["model_latency"]["coverage"])
        base = row()
        del base["latency_ms"]
        del base["prompt_token_ids"]
        del base["completion_token_ids"]
        report = summarize_traces([base])
        self.assertEqual(report["model_latency"]["coverage"], 0)
        self.assertIsNone(report["model_latency"]["median_ms"])
        self.assertIsNone(report["model_latency"]["p95_ms"])
        for value in report["successful_model_token_capture"].values():
            self.assertIsNone(value["observed_token_ids"])
            self.assertEqual(value["coverage"], 0)
        blocked = summarize_traces([row(status="error", allowed=False)])
        self.assertIsNone(blocked["successful_model_latency"]["coverage"])
        self.assertIsNone(blocked["successful_model_token_capture"]["prompt"]["coverage"])

    def test_invalid_measurement_is_not_zero_or_coerced(self):
        for invalid in (None, "10", False, 0, -1, float("inf"), float("nan"), 10**400):
            with self.subTest(invalid=invalid):
                report = summarize_traces([row(latency_ms=invalid)])
                self.assertEqual(report["model_latency"]["measured_records"], 0)
        for invalid in (None, [], "123", ["1"], [True], [-1], [1.0], [0, None]):
            with self.subTest(invalid=invalid):
                report = summarize_traces([row(prompt_token_ids=invalid)])
                capture = report["successful_model_token_capture"]
                self.assertIsNone(capture["prompt"]["observed_token_ids"])
                self.assertIsNone(capture["paired_total"]["observed_token_ids"])
        report = summarize_traces([row(prompt_token_ids=[0], latency_ms=1e308)] * 2)
        self.assertEqual(report["model_latency"]["median_ms"], 1e308)
        self.assertEqual(
            report["successful_model_token_capture"]["prompt"]["observed_token_ids"], 2
        )

    def test_structural_errors(self):
        for bad in (
            None,
            {},
            row(kind=""),
            row(status=""),
            row(allowed="false"),
            row(status="ok", allowed=False),
            row(status="error", allowed=True),
            row(status="blocked_intercept", allowed=True),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize_traces([bad])

    def test_fixed_aggregate_does_not_echo_trace_data(self):
        # Deliberately synthetic sentinels standing in for sensitive fields.
        report = summarize_traces(
            [
                row(
                    session_id="SECRET_SESSION_TEST",
                    endpoint="SECRET_ENDPOINT_TEST",
                    status="SECRET_STATUS_TEST",
                    reason="SECRET_REASON_TEST",
                    shadow_flags=[{"note": "SECRET_REFEREE_TEST"}],
                    kind="model_call",
                    dataset_tier="credentialed",
                )
            ]
        )
        self.assertNotIn("SECRET_", json.dumps(report))
        self.assertEqual(report["model_status_counts"]["other"], 1)
        self.assertEqual(scan_for_phi_and_ids({**report, "dataset_tier": "credentialed"}), [])

    def test_jsonl_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            rows = [row(latency_ms=i) for i in (1, 2, 3, 4)]
            trace.write_text("\n" + "\n\n".join(json.dumps(record) for record in rows))
            expected = summarize_traces(rows)
            self.assertEqual(summarize_trace_file(trace), expected)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(main([str(trace)]), 0)
            self.assertEqual(json.loads(stdout.getvalue()), expected)
            self.assertEqual(expected["model_latency"]["median_ms"], 2.5)
            self.assertEqual(expected["model_latency"]["p95_ms"], 4)
            with patch("mcharness.trace_summary.scan_for_phi_and_ids", return_value=[object()]):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main([str(trace)]), 2)

    def test_cli_fails_closed_without_echoing_input(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "SENSITIVE_FILENAME_TEST.jsonl"
            for raw in (
                None,
                "not valid SECRET_INPUT",
                "[]",
                '{"kind":"model_call"}',
                '{"kind":"x","kind":"y"}',
                '{"latency_ms":NaN}',
                "[" * 1500,
            ):
                if raw is not None:
                    trace.write_text(raw)
                with self.subTest(raw=raw), contextlib.redirect_stdout(io.StringIO()) as out:
                    with contextlib.redirect_stderr(io.StringIO()) as err:
                        self.assertEqual(main([str(trace)]), 2)
                    self.assertEqual(out.getvalue(), "")
                    self.assertNotIn("SECRET", err.getvalue())
                    self.assertNotIn(trace.name, err.getvalue())


if __name__ == "__main__":
    unittest.main()
