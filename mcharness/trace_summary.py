"""Summarize recorded host-side interception traces without exporting trace rows."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from statistics import median_high, median_low
from typing import Any

from mcharness.provenance import scan_for_phi_and_ids

_STATUSES = (
    "ok",
    "blocked_egress",
    "blocked_gate",
    "blocked_intercept",
    "stopped",
    "error",
    "other",
)
_TOKEN_FIELDS = ("prompt_token_ids", "completion_token_ids")


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _latency(value: Any) -> float | None:
    # TraceRecord defaults to zero, which cannot be distinguished from measured zero.
    if type(value) not in (int, float):
        return None
    try:
        measured = float(value)
    except OverflowError:
        return None
    return measured if math.isfinite(measured) and measured > 0 else None


def _latency_summary(values: list[float], eligible: int) -> dict[str, Any]:
    ordered = sorted(values)
    count = len(ordered)
    # Avoid overflow when averaging two large finite values.
    median = None
    p95 = None
    if count:
        lower, upper = median_low(ordered), median_high(ordered)
        median = lower + (upper - lower) / 2
        p95 = ordered[math.ceil(0.95 * count) - 1]
    return {
        "eligible_records": eligible,
        "measured_records": count,
        "coverage": _fraction(count, eligible),
        "median_ms": median,
        "p95_ms": p95,
    }


def _token_count(value: Any) -> int | None:
    # Empty arrays also represent unavailable capture in TraceRecord.
    if (
        isinstance(value, (list, tuple))
        and value
        and all(type(token) is int and token >= 0 for token in value)
    ):
        return len(value)
    return None


def _token_summary(total: int, measured: int, eligible: int) -> dict[str, Any]:
    return {
        "eligible_records": eligible,
        "measured_records": measured,
        "coverage": _fraction(measured, eligible),
        "observed_token_ids": total if measured else None,
    }


def summarize_traces(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate JSON-style TraceRecord rows (or ``TraceRecord.to_dict()``).

    Unknown status strings are counted in a fixed bucket, never echoed.
    Only successful model-call records contribute token counts. The captured IDs
    can omit choices or represent replayed responses, not actual upstream usage.
    """
    n_rows = n_model = 0
    statuses = dict.fromkeys(_STATUSES, 0)
    latencies: list[float] = []
    ok_latencies: list[float] = []
    token_totals = [0, 0, 0]
    token_measured = [0, 0, 0]
    for row in rows:
        n_rows += 1
        if not isinstance(row, Mapping):
            raise ValueError("Trace row must be an object.")
        kind, status, allowed = row.get("kind"), row.get("status"), row.get("allowed")
        if not isinstance(kind, str) or not kind or not isinstance(status, str) or not status:
            raise ValueError("Trace row requires nonempty kind and status strings.")
        if not isinstance(allowed, bool):
            raise ValueError("Trace row requires a boolean allowed field.")
        if status in _STATUSES[:-1] and allowed != (status == "ok"):
            raise ValueError("Trace row has inconsistent status and allowed fields.")
        if kind != "model_call":
            continue
        n_model += 1
        bucket = status if status in _STATUSES[:-1] else "other"
        statuses[bucket] += 1
        latency = _latency(row.get("latency_ms"))
        if latency is not None:
            latencies.append(latency)
        if status != "ok":
            continue
        if latency is not None:
            ok_latencies.append(latency)
        counts = [_token_count(row.get(field)) for field in _TOKEN_FIELDS]
        if counts[0] is not None and counts[1] is not None:
            counts.append(counts[0] + counts[1])
        else:
            counts.append(None)
        for index, count in enumerate(counts):
            if count is not None:
                token_totals[index] += count
                token_measured[index] += 1
    ok = statuses["ok"]
    tokens = {
        label: _token_summary(token_totals[i], token_measured[i], ok)
        for i, label in enumerate(("prompt", "completion", "paired_total"))
    }
    return {
        "schema_version": 1,
        "trace_records": n_rows,
        "model_call_records": n_model,
        "non_model_records": n_rows - n_model,
        "model_status_counts": statuses,
        "confirmed_ok_fraction": _fraction(ok, n_model),
        "model_latency": _latency_summary(latencies, n_model),
        "successful_model_latency": _latency_summary(ok_latencies, ok),
        "successful_model_token_capture": tokens,
    }


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON key.")
        obj[key] = value
    return obj


def _reject_constant(_: str) -> Any:
    raise ValueError("Non-standard JSON constant.")


def _read_rows(path: Path) -> Iterator[Mapping[str, Any]]:
    # Read incrementally and do not use the rollout loader, which coerces missing
    # measurements to zero and coerces booleans/strings into numeric fields.
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(
                    line, object_pairs_hook=_unique_object, parse_constant=_reject_constant
                )


def summarize_trace_file(path: str | Path) -> dict[str, Any]:
    """Read host trace JSONL and return a fixed-schema aggregate report."""
    return summarize_traces(_read_rows(Path(path)))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_jsonl", type=Path, help="Host-side TraceRecord JSONL file.")
    args = parser.parse_args(argv)
    try:
        report = summarize_trace_file(args.trace_jsonl)
        if scan_for_phi_and_ids(report):
            raise ValueError("Aggregate did not pass export checks.")
        rendered = json.dumps(report, indent=2, allow_nan=False)
    except (OSError, ValueError, RecursionError):
        # Errors may contain input-controlled paths or data; do not echo them.
        print("Could not produce a valid aggregate trace summary.", file=sys.stderr)
        return 2
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
