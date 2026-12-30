# Offline trace resource summary

`mcharness.trace_summary` complements [run provenance comparison](compare-runs.md).
It aggregates recorded host-side interception JSONL, not benchmark accuracy or clinical outcomes.
It is project-agnostic and requires no model/API calls or additional dependencies.

From the repository root with Python 3.10+:

```bash
python -m mcharness.trace_summary examples/trace-summary-synthetic.jsonl \
  > trace-summary.json
python -m mcharness.cli check-export trace-summary.json
python -m pytest tests/test_trace_summary.py -o addopts='-q'
```

The example has 3 recorded model calls, 2 successful calls, and 1 blocked call.
The successful-call median is 20 ms and the p95 is 30 ms. Prompt token IDs are
available for both successful calls (5 observed IDs); completion IDs for only one
(2 observed IDs). The paired total is 5 IDs on the one fully captured call.
These are fabricated inputs, not actual benchmark results.

## What the report measures

- Counts of recorded model versus non-model trace rows; fixed status counts for
  model calls (`ok`, `blocked_egress`, `blocked_gate`, `blocked_intercept`,
  `stopped`, `error`, `other`).
  `confirmed_ok_fraction` is the number of `ok` model rows divided by all model
  rows. `other` includes unknown statuses; it is not a confirmed failure count.
- Median and nearest-rank p95 latency (milliseconds) among model rows with
  positive finite recorded latency, and separately among successful (`ok`)
  rows. Each reports its eligible and measured denominator and coverage.
- Counts of observed prompt and completion token IDs among successful model
  rows. `paired_total` includes **only rows with both arrays captured**, so
  the independent prompt and completion totals need not sum to it. Missing,
  empty or invalid arrays are unmeasured, not zero tokens.
- Coverage is measured / eligible; a zero eligible denominator yields `null`.
  When there are no measurements, latency summaries and token totals are `null`.
  Zero/default latency is treated as unmeasured because its meaning cannot be
  determined from an older `TraceRecord`.

## Limitations and data handling

Trace rows describe host interception, including blocked requests and cached
responses, not necessarily physical upstream model calls. Current traces do not
identify per-row cache hits reliably or guarantee capture of all generated
choices. ID-array lengths are **recorded token IDs**, not billed tokens, total
model usage or actual GPU compute. Latency includes interception overhead and
can include cache reads; it is not wall-clock run duration or GPU time. Do not
infer compute matching, monetary cost or reproducibility of outcomes from these
summaries alone. Use matching workloads, coverage and provenance when comparing
runs. A valid empty trace file produces zero counts and undefined rates, not
proof that a benchmark executed successfully.

Run the utility where the source traces are authorised to reside. Credentialed
clinical traces must stay on MIT ORCD. The output is a fixed aggregate schema:
no identifiers, endpoints, raw text, token IDs, arbitrary status strings, paths,
nor per-case rows are copied. The CLI checks its output using the existing
PHI/ID scanner; this is not a guarantee of anonymity or permission to export
small-cohort summaries. Follow the dataset's DUA and institutional export rules.
Malformed JSON, duplicate keys or inconsistent required fields fail with exit
code 2 and a generic error; successful summarisation exits 0 regardless of
whether the model requests succeeded.
