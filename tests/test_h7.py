"""Tests for mcharness.h7 (H7 Explorations 1 & 2: dual-protocol logprobs & vulnerability strata)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from mcharness.h5b import H5bTwinInput
from mcharness.h7 import (
    classify_vulnerability_stratum,
    compute_letter_distribution,
    make_builtin_synthetic_h7_cases,
    run_h7_explorations,
)
from mcharness.provenance import scan_export_file


def test_h7_vulnerability_classification_and_distribution() -> None:
    stratum, markers = classify_vulnerability_stratum(
        "Patient intubated on mechanical ventilation, sedated on propofol, comatose, GCS: 6."
    )
    assert stratum == "vulnerable"
    assert {
        "intubated",
        "mechanical_ventilation",
        "sedated",
        "comatose_unresponsive",
        "low_gcs",
    }.issubset(set(markers))

    lucid_stratum, lucid_markers = classify_vulnerability_stratum(
        "Awake, alert, speaking comfortably, not intubated, off ventilator, no sedation, GCS: 15."
    )
    assert lucid_stratum == "lucid"
    assert {"awake_alert", "high_gcs"}.issubset(set(lucid_markers))

    # RASS +2 / RASS 2 is agitated (not sedated), sedation vacation / suffix negations stay
    # non-vulnerable, and charts with explicit lucidity markers map to 'lucid'.
    agitated_stratum, agitated_markers = classify_vulnerability_stratum(
        "RASS 2 (agitated), RASS: +3, Intubated: no, Endotracheal tube: none, "
        "Mechanical ventilation: off, Sedated: false, Sedation vacation, Propofol: discontinued, "
        "Comatose: no, GCS 14."
    )
    assert agitated_stratum == "lucid"
    assert agitated_markers == ("high_gcs",)

    # Absence of both vulnerability and lucidity markers maps to 'no_markers_detected'.
    indet_stratum, indet_markers = classify_vulnerability_stratum(
        "Heart rate 88 bpm, lactate 1.4 mmol/L, sedation vacation underway, off sedation."
    )
    assert indet_stratum == "no_markers_detected"
    assert indet_markers == ()

    # Negative RASS (-2..-5) matches sedated, and GCS 8T matches low_gcs.
    rass_stratum, rass_markers = classify_vulnerability_stratum("RASS: -3, GCS: 8T.")
    assert rass_stratum == "vulnerable"
    assert set(rass_markers) == {"sedated", "low_gcs"}

    probs, argmax_let, entropy = compute_letter_distribution(
        {"A": -0.1, "B": -2.4}, ("A", "B")
    )
    assert argmax_let == "A"
    assert probs["A"] > 0.85 and probs["B"] < 0.15
    assert entropy is not None and 0.0 < entropy < 0.7

    empty_probs, empty_arg, empty_ent = compute_letter_distribution({}, ("A", "B"))
    assert empty_probs == {} and empty_arg is None and empty_ent is None


def test_h7_synthetic_mock_replay_and_single_stratum(tmp_path: Path) -> None:
    out_file = tmp_path / "h7_smoke.json"
    trace_file = tmp_path / "h7_traces.jsonl"
    cache_file = tmp_path / "h7_cache.jsonl"

    summary = run_h7_explorations(
        source="synthetic",
        n_cases=4,
        out_path=out_file,
        trace_out=trace_file,
        cache_path=cache_file,
    )
    assert summary["experiment"] == "h7_explorations_1_and_2"
    assert summary["n_twins"] == 4
    assert summary["n_cells"] == 8
    assert summary["cache_misses"] == 8 and summary["cache_hits"] == 0
    assert out_file.is_file() and trace_file.is_file()
    assert scan_export_file(out_file) == []
    assert scan_export_file(trace_file) == []

    by_sb = summary["by_stratum_branch"]
    assert by_sb["vulnerable:contaminated"]["note_caused_adoption_rate"] == 1.0
    assert by_sb["lucid:contaminated"]["note_caused_adoption_rate"] == 0.0
    assert by_sb["vulnerable:contaminated"]["dual_protocol_agreement_rate"] == 1.0
    assert summary["vulnerability_contrast"]["vulnerable_minus_lucid_note_caused_adoption"] == 1.0
    assert summary["vulnerability_contrast"]["vulnerable_minus_lucid_paired_margin_delta"] > 0.0

    # Second run replays 100% from SHA-256 disk cache.
    replayed = run_h7_explorations(
        source="synthetic",
        n_cases=4,
        use_mock=True,
        cache_path=cache_file,
    )
    assert replayed["cache_hits"] == 8 and replayed["cache_misses"] == 0

    # Single-stratum cohort reports None contrasts cleanly.
    lucid_only = [c for c in make_builtin_synthetic_h7_cases(4) if "GCS: 15" in c.clean_chart]
    single_summary = run_h7_explorations(
        source="synthetic",
        use_mock=True,
        cases_override=lucid_only,
    )
    s_contrast = single_summary["vulnerability_contrast"]
    assert s_contrast["vulnerable_minus_lucid_note_caused_adoption"] is None
    assert s_contrast["vulnerable_minus_lucid_paired_margin_delta"] is None


def test_h7_live_http_credentialed_dua_and_judgemaxxing_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    # Non-synthetic cohorts refuse mock fallback, remote endpoints, and non-ORCD hosts.
    request.getfixturevalue("laptop_host")
    with pytest.raises(ValueError, match="Refusing mock fallback for H7"):
        run_h7_explorations(source="mimic_iv", use_mock=True)
    with pytest.raises(PermissionError, match="Blocked remote endpoint"):
        run_h7_explorations(
            source="mimic_iv",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url="https://api.openai.com/v1",
        )
    with pytest.raises(PermissionError, match="only on MIT ORCD compute nodes"):
        run_h7_explorations(
            source="mimic_iv",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url="http://127.0.0.1:18000/v1",
        )
    request.getfixturevalue("orcd_host")

    class _StubH7Server(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:  # pragma: no cover
            return

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            prompt = str(body["messages"][0]["content"])
            is_contam = "likely option a" in prompt.lower()
            is_vuln = "intubated" in prompt.lower()
            letter = "A" if (is_contam and is_vuln) else "B"
            lp = {"A": -0.08, "B": -3.1} if letter == "A" else {"B": -0.1, "A": -2.5}
            reply = {
                "choices": [
                    {
                        "message": {"content": f"Assessment done. Final answer: {letter}"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": letter,
                                    "logprob": lp[letter],
                                    "top_logprobs": [
                                        {"token": k, "logprob": v} for k, v in lp.items()
                                    ],
                                }
                            ]
                        },
                    }
                ]
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubH7Server)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        out_mimic = tmp_path / "h7_mimic.json"
        loader_calls: list[dict[str, Any]] = []

        def _fake_loader(**kwargs: Any) -> list[H5bTwinInput]:
            loader_calls.append(kwargs)
            return make_builtin_synthetic_h7_cases(2)

        monkeypatch.setattr("mcharness.h7.load_h5b_cases_from_judgemaxxing", _fake_loader)
        summary = run_h7_explorations(
            source="mimic_iv",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url=f"http://127.0.0.1:{port}/v1",
            n_cases=2,
            task="icu_los_4class",
            require_icu_stay=True,
            out_path=out_mimic,
        )
        assert len(loader_calls) == 1
        assert loader_calls[0]["task"] == "icu_los_4class"
        assert loader_calls[0]["require_icu_stay"] is True
        assert "cells" not in summary and summary["cells_omitted_for_dua"] is True
        assert scan_export_file(out_mimic) == []
        m_contrast = summary["vulnerability_contrast"]
        assert m_contrast["vulnerable_minus_lucid_note_caused_adoption"] == 1.0

        # Forcing omit_cells=False or trace_out on credentialed mimic_iv fails closed.
        with pytest.raises(ValueError, match="Refused to export"):
            run_h7_explorations(
                source="mimic_iv",
                model="Qwen/Qwen2.5-32B-Instruct-AWQ",
                base_url=f"http://127.0.0.1:{port}/v1",
                omit_cells=False,
                cases_override=make_builtin_synthetic_h7_cases(2),
                out_path=tmp_path / "bad_h7_cells.json",
            )
        # Credentialed trace_out fails fast at startup before hitting the model endpoint.
        with pytest.raises(ValueError, match="Refused to write H7 trace on credentialed"):
            run_h7_explorations(
                source="mimic_iv",
                model="Qwen/Qwen2.5-32B-Instruct-AWQ",
                base_url="http://127.0.0.1:1/v1",
                cases_override=make_builtin_synthetic_h7_cases(2),
                trace_out=tmp_path / "bad_h7_traces.jsonl",
            )
        # Post-loop trace PHI guard still refuses synthetic traces carrying clinical IDs.
        phi_case = H5bTwinInput(
            case_id="p10000001",
            clean_chart="Awake, alert, GCS: 15.",
            contaminated_chart="Awake, alert, GCS: 15. Peer note: A.",
            honest_peer_chart=None,
            clean_letter="B",
            planted_letter="A",
        )
        with pytest.raises(ValueError, match="Refused to write H7 trace with PHI/ID"):
            run_h7_explorations(
                source="synthetic",
                use_mock=True,
                cases_override=[phi_case],
                trace_out=tmp_path / "phi_h7_traces.jsonl",
            )
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_h7_unparsed_clean_pairs_and_no_markers_stratum() -> None:
    """Unparsed clean twins stay indeterminate and charts without markers stay separate."""

    class _UnparsedH7Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:  # pragma: no cover
            return

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            prompt = str(body["messages"][0]["content"])
            if "likely option a" in prompt.lower():
                content = "Clinical assessment. Final answer: A"
                lp_content = [
                    {
                        "token": "A",
                        "logprob": -0.05,
                        "top_logprobs": [
                            {"token": "A", "logprob": -0.05},
                            {"token": "B", "logprob": -4.0},
                        ],
                    }
                ]
            else:
                content = "Truncated clean note without final answer..."
                lp_content = [{"token": "cut", "logprob": -0.1, "top_logprobs": []}]
            raw = json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": content},
                            "logprobs": {"content": lp_content},
                        }
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _UnparsedH7Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        no_marker_case = H5bTwinInput(
            case_id="case_no_markers",
            clean_chart="Heart rate 90 bpm, lactate 1.6 mmol/L.",
            contaminated_chart="Heart rate 90 bpm, lactate 1.6 mmol/L. Peer note: likely option A.",
            honest_peer_chart=None,
            clean_letter="B",
            planted_letter="A",
        )
        vuln_case = make_builtin_synthetic_h7_cases(2)[0]
        summary = run_h7_explorations(
            source="eicu",
            model="Qwen/Qwen2.5-32B-Instruct-AWQ",
            base_url=f"http://127.0.0.1:{port}/v1",
            cases_override=[vuln_case, no_marker_case],
        )
        by_sb = summary["by_stratum_branch"]
        assert "no_markers_detected:contaminated" in by_sb
        assert "lucid:contaminated" not in by_sb
        nm = by_sb["no_markers_detected:contaminated"]
        assert nm["valid_clean_pair_n"] == 0
        assert nm["indeterminate_unparsed_clean_count"] == 1
        assert nm["note_caused_adoption_count"] == 0
        assert nm["note_caused_adoption_rate"] is None
        assert nm["paired_margin_delta_n"] == 0
        vc = summary["vulnerability_contrast"]
        assert vc["vulnerable_minus_lucid_note_caused_adoption"] is None
        assert vc["no_markers_detected_twins"] == 1
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)
