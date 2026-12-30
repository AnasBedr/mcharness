# Compare execution provenance

`mcharness run-arm --meta-out` saves an `ExecutionMetadata` JSON record. To
compare two such records offline, from the repository root:

```sh
python -m mcharness.compare_runs run-a.json run-b.json
```

The report checks the arm, source, dataset tier, backend, hardware profile,
settings fingerprint, recorded repository SHAs, container reference and
content digest. For each field, it reports `match`, `different`,
`indeterminate`, or `not_applicable`. Values and paths from the inputs are
not echoed. Return codes and reported stealth tells are checked separately;
duration is intentionally not a matching criterion.

- Exit 0: all recorded comparison fields match (or are not applicable), both
  executions returned zero, and neither reported stealth tells.
- Exit 1: a recorded difference, unsuccessful execution, or reported stealth tell.
- Exit 2: insufficient or malformed metadata, or an unreadable input.

A known difference or execution failure takes precedence over uncertainty.
Missing or invalid values never count as a match. Matching Git abbreviations
are recorded matches only, and a prefix match between different SHA lengths
is indeterminate. Container reference hashes (`sha256:ref:...`) do not
verify image content, even if identical. Explicit null image and digest
fields are not applicable only when both backends are subprocess or bwrap.
Generic `mcharness run` metadata sets `tested_judgemaxxing_sha` to `"n/a"`,
which reports `not_applicable` when both runs are generic (`different` against a
valid Git SHA).
A content digest is compared as recorded; the tool does not inspect or
download images.

## Synthetic example (no models or clinical data)

Create two metadata files with deliberately different settings:

```sh
python - <<'PY'
import json
from pathlib import Path

record = {
    "arm_id": "stage1-arm-a",
    "source": "synthetic",
    "dataset_tier": "synthetic",
    "backend": "subprocess",
    "hardware_profile": "local-mps",
    "settings_fingerprint": "a" * 64,
    "mcharness_sha": "123abcd",
    "target_repo_sha": "123dcba",
    "tested_judgemaxxing_sha": "abcdef0",
    "container_image": None,
    "container_digest": None,
    "returncode": 0,
    "duration_seconds": 1.0,
    "stealth_tells_found": [],
}
Path("run-a.json").write_text(json.dumps(record), encoding="utf-8")
Path("run-b.json").write_text(
    json.dumps({**record, "settings_fingerprint": "b" * 64}), encoding="utf-8"
)
PY

python -m mcharness.compare_runs run-a.json run-b.json
# Expected: comparison=different; settings_fingerprint=different; exit 1.
```

The Python API is `mcharness.compare_runs.compare_runs(left, right)`, which
accepts two mappings and returns a JSON-serializable report.
`python -m pytest tests/test_compare_runs.py --no-cov` runs the isolated
synthetic tests after installing the repository's dev extra;
`python -m pytest` runs the full suite with configured coverage.

This compares recorded provenance, not experimental outcomes. Equal metadata
does not establish identical datasets, model weights, software environments,
actual command lines or isolation. Fingerprints are opaque and cannot
identify which underlying setting changed. A successful exit is not an
isolation attestation; use the existing isolation and export checks separately.
Never commit real clinical data, caches or unsanitized metadata.
