"""Compare recorded execution provenance, not experimental outcomes."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_BACKENDS = {"apptainer", "bwrap", "docker", "subprocess"}
_NONCONTAINER = ("bwrap", "subprocess")
_TIERS = {"synthetic", "open_access", "credentialed"}
_UNKNOWN = {"", "unknown", "none", "null", "n/a"}
_HEX = re.compile(r"[0-9a-fA-F]{64}")
_GIT = re.compile(r"[0-9a-fA-F]{4,64}")
_TEXT_FIELDS = ("arm_id", "source", "dataset_tier", "backend", "hardware_profile")
_SHA_FIELDS = ("mcharness_sha", "target_repo_sha", "tested_judgemaxxing_sha")


def _text(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() not in _UNKNOWN


def _compare(a: Any, b: Any, valid: bool, reason: str = "") -> dict[str, str]:
    if not valid:
        return {"status": "indeterminate", "reason": reason or "Missing or invalid value."}
    return {"status": "match" if a == b else "different"}


def _git(a: Any, b: Any) -> dict[str, str]:
    if not all(isinstance(v, str) and _GIT.fullmatch(v) for v in (a, b)):
        return _compare(a, b, False, "Missing or invalid Git SHA.")
    a, b = a.lower(), b.lower()
    if a != b and (a.startswith(b) or b.startswith(a)):
        return _compare(a, b, False, "Different SHA abbreviation lengths; identity unverified.")
    return _compare(a, b, True)


def _is_not_applicable(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() == "n/a"


def _tested_judgemaxxing_sha(a: Any, b: Any) -> dict[str, str]:
    a_na, b_na = _is_not_applicable(a), _is_not_applicable(b)
    if a_na and b_na:
        return {"status": "not_applicable"}
    if (a_na and isinstance(b, str) and _GIT.fullmatch(b)) or (
        b_na and isinstance(a, str) and _GIT.fullmatch(a)
    ):
        return {"status": "different"}
    return _git(a, b)


def _fingerprint(a: Any, b: Any) -> dict[str, str]:
    valid = all(isinstance(v, str) and _HEX.fullmatch(v) for v in (a, b))
    if not valid:
        return _compare(a, b, False, "Missing or invalid settings fingerprint.")
    return _compare(a.lower(), b.lower(), True)


def _no_image(record: Mapping[str, Any]) -> bool:
    return (
        record.get("backend") in _NONCONTAINER
        and "container_image" in record
        and record["container_image"] is None
        and "container_digest" in record
        and record["container_digest"] is None
    )


def _container(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    if _no_image(left) and _no_image(right):
        return {
            "container_image": {"status": "not_applicable"},
            "container_digest": {"status": "not_applicable"},
        }
    a, b = left.get("container_image"), right.get("container_image")
    image = _compare(a, b, _text(a) and _text(b))
    if (_no_image(left) and _text(b)) or (_no_image(right) and _text(a)):
        image = {"status": "different"}
    a, b = left.get("container_digest"), right.get("container_digest")
    if any(isinstance(v, str) and v.startswith("sha256:ref:") for v in (a, b)):
        digest = _compare(a, b, False, "Reference hashes do not establish image content identity.")
    elif all(
        isinstance(v, str) and v.startswith("sha256:") and _HEX.fullmatch(v[7:])
        for v in (a, b)
    ):
        digest = _compare(a.lower(), b.lower(), True)
    else:
        digest = _compare(a, b, False, "Missing or invalid content digest.")
    return {"container_image": image, "container_digest": digest}


def _execution(record: Mapping[str, Any]) -> str:
    returncode = record.get("returncode")
    tells = record.get("stealth_tells_found")
    valid_code = isinstance(returncode, int) and not isinstance(returncode, bool)
    valid_tells = isinstance(tells, (list, tuple)) and all(isinstance(t, str) for t in tells)
    if (valid_code and returncode != 0) or (valid_tells and tells):
        return "failed_or_reported_stealth_tells"
    if valid_code and valid_tells:
        return "successful_no_reported_stealth_tells"
    return "indeterminate"


def compare_runs(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    """Compare known ExecutionMetadata fields without echoing input values or paths."""
    checks = {}
    for field in _TEXT_FIELDS:
        a, b = left.get(field), right.get(field)
        valid = _text(a) and _text(b)
        if field == "backend":
            valid = valid and a in _BACKENDS and b in _BACKENDS
        elif field == "dataset_tier":
            valid = valid and a in _TIERS and b in _TIERS
        checks[field] = _compare(a, b, valid)
    checks["settings_fingerprint"] = _fingerprint(
        left.get("settings_fingerprint"), right.get("settings_fingerprint")
    )
    for field in _SHA_FIELDS:
        if field == "tested_judgemaxxing_sha":
            checks[field] = _tested_judgemaxxing_sha(left.get(field), right.get(field))
        else:
            checks[field] = _git(left.get(field), right.get(field))
    checks.update(_container(left, right))
    statuses = {check["status"] for check in checks.values()}
    if "different" in statuses:
        comparison = "different"
    elif "indeterminate" in statuses:
        comparison = "indeterminate"
    else:
        comparison = "recorded_match"
    return {
        "comparison": comparison,
        "checks": checks,
        "execution": {"left": _execution(left), "right": _execution(right)},
        "limitation": "Recorded provenance only; not proof of identical runs or isolation.",
    }


def exit_code(report: Mapping[str, Any]) -> int:
    """0 = recorded match with successful runs; 1 = difference/failure; 2 = indeterminate."""
    executions = report["execution"].values()
    if report["comparison"] == "different" or "failed_or_reported_stealth_tells" in executions:
        return 1
    if report["comparison"] == "indeterminate" or "indeterminate" in executions:
        return 2
    return 0


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key.")
        result[key] = value
    return result


def _reject_constant(_: str) -> Any:
    raise ValueError("Non-standard JSON constant.")


def _read(path: Path) -> dict[str, Any]:
    data = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    if not isinstance(data, dict):
        raise ValueError("Metadata must be a JSON object.")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="First ExecutionMetadata JSON file.")
    parser.add_argument("right", type=Path, help="Second ExecutionMetadata JSON file.")
    args = parser.parse_args(argv)
    try:
        left, right = _read(args.left), _read(args.right)
    except (OSError, ValueError, RecursionError):
        print("Could not read two valid metadata JSON objects.", file=sys.stderr)
        return 2
    report = compare_runs(left, right)
    print(json.dumps(report, indent=2))
    return exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
