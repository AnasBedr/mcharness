# AGENTS.md — Repository Rules for `mcharness`

All automated coding agents and human contributors working in `criticaldata/mcharness` must follow these rules.

## 1. Review Everything Twice (All Work Will Be Scrutinized)

- Check every code change, CLI flag, SLURM script, documentation claim, and test **twice** for both **comprehensiveness** and **accuracy** before committing, opening a PR, or reporting completion.
- Verify every referenced upstream entry point, CLI flag, hardware limit, and file path against the real source files—never guess or rely on memory.

## 2. Extract and Verify All References from DOIs

- References will be scrutinized in depth. Never invent, guess, or manually reconstruct bibliographic citations.
- Whenever a paper has a DOI, extract its authoritative APA citation directly from `citation.doi.org`:

  ```bash
  curl -s "https://citation.doi.org/format?doi=10.1145/2783446.2783605&style=apa&lang=en-US"
  ```

  *(Always quote the URL in shell commands so `&` is not parsed as a background operator.)*
- For preprints without a DOI (e.g. arXiv-only) or GitHub/docs links, verify the exact title, authors, URL, and commit SHA/date directly from the live source.

## 3. Do Not Re-Invent the Wheel

- Before building any new component, utility, protocol, or integration, run a short targeted search for:
  1. Well-maintained external open-source libraries (e.g., `inspect-ai`, `control-arena`, `verifiers`, `prime-rl`, standard library / PyPI packages).
  2. Existing repositories and documentation under `criticaldata/*` (e.g., `criticaldata/mit` for canonical MIT ORCD onboarding docs, `criticaldata/judgemaxxing`, `criticaldata/dojo`, `criticaldata/agoraworkshop`).
- Prefer reusing, wrapping, or linking to canonical upstream libraries and docs rather than duplicating or re-implementing them.

## 4. Ultrafast Test Suite with >95% Coverage

- Keep the test suite **ultrafast** (target `< 2s` full run) using in-memory / local mocks and lightweight subprocesses—never add slow network or GPU dependencies to default unit tests.
- Maintain **>95% combined line + branch coverage** (enforced by `pyproject.toml`) and **zero lint errors**:

  ```bash
  pytest --durations=3
  ruff check .
  ```

## 5. Clinical DUA & Isolation Invariants

- Credentialed clinical cohorts (`MIMIC-IV`, full `eICU`, `Healthcare InSilico`) must run strictly on institutional MIT ORCD compute with zero outbound network (`--net --network=none`) and local open-weight models only.
- Never commit raw clinical tables, notes, patient/stay IDs, call caches, credentials, or private screenshots. Verify exported JSONs with `mcharness check-export`.

## 6. Software Release Hygiene (Exclude Manuscript Artifacts)

- Keep GitHub software releases strictly focused on library code, tests, examples, and technical documentation: never bundle manuscript folders (`docs/manuscript/`) or compiled manuscript PDFs (`main.pdf`) inside software releases.
- Maintain `docs/manuscript/ export-ignore` in `.gitattributes` so `git archive` and GitHub's auto-generated release source tarballs/zips exclude the manuscript folder, and do not attach manuscript PDFs as GitHub release assets.
- Before publishing any release tag, verify `git archive HEAD | tar -t | grep -i manuscript` returns no matches.

## 7. CRediT-AI Self-Disclosure (Commit & PR Provenance)

- All coding agents assisting contributors in `criticaldata/mcharness` must disclose their mediation following **CRediT-AI** (Braun, *Nature* 657, 34–36, 2026, `https://doi.org/10.1038/d41586-026-02686-z`) anchored to the 14 ANSI/NISO Z39.104-2022 CRediT roles.
- Whenever an AI assistant materially shapes a commit, pull request, code review, or documentation/manuscript edit (excluding passive IDE autocomplete or deterministic formatters such as `ruff`), include structured provenance trailers in the commit message or PR description:

  ```text
  AI-Model: <Model Name and Version>
  AI-Effort: <Reasoning/Thinking Effort, e.g., Low | Medium | High | N/A>
  AI-Interface: <Harness/Tool and Execution Mode, e.g., Google Antigravity (cloud) | Claude Code (cloud) | OpenAI Codex (cloud) | Cursor (cloud) | local vLLM>
  AI-Role: <NISO CRediT role(s), e.g., Software, Validation, Supervision>
  AI-Mediation: Assistance in <concise functional purpose>
  ```

- Agents never hold human CRediT authorship roles and never bear `Verification and accountability` (which is strictly `Human-only`). Clearly separate AI assistants acting as scholarly mediators from open-weight or commercial models evaluated as research objects by the harness.
