<!--
Tier scale: T0 docs/check-only; T1 medium fix in existing module; T2 larger/cross-cutting; T3 infra/migration/major architecture.
Linear: use a full https://linear.app/... issue URL or N/A only.
Gates: advisory — report ruff, pytest, packet eval GATE PASS, verify-packet ci-headless; optional dryer/crapper if on PATH; no mutator; header format is not CI-blocking.
-->

## Tier

<!-- T0 | T1 | T2 | T3 — see HTML comment at top of this file -->

Tier:

## Models

<!-- implementer model, reviewer model (e.g. composer-2.5 implementer, grok-4.7 review) -->

Models:

## Linear

<!-- Example: https://linear.app/gman-personal-projects/issue/GMA-412 — or N/A -->

Linear:

## Summary

<!-- What changed and why; link DESIGN.md or eval docs when behavior shifts -->

Summary:

## Gates

<!-- Advisory only: exit codes for ruff, filtered pytest, packet eval (GATE PASS), verify-packet ci-headless; note dryer/crapper if run -->

Gates:

## Blast radius

<!-- What this change can break: callers, eval numbers, CLI/JSON output, CI. `N/A (docs only)` for docs-only diffs. Matches agent-bootstrap's checklist item; skills/blast-radius/SKILL.md lives in the agent-bootstrap repo. -->

Blast radius:

- [ ] Blast radius considered (`skills/blast-radius/SKILL.md` in the agent-bootstrap repo) for non-docs diffs

## Verification evidence

<!-- Blocking (GMA-760, pr-body workflow): one line per kind, seconds with a baseline commit on main.
     Example: 12.4s (baseline 11.6s on main 46d23a0)
     N/A (docs-only) for both kinds on docs-only diffs; N/A (no build step) is valid for build only. -->

- Local test runtime: <!-- e.g. 12.4s (baseline 11.6s on main 46d23a0) -->
- Local build runtime: <!-- e.g. 8.1s (baseline 7.9s on main 46d23a0), or N/A (no build step) -->

## Verification

- [ ] `python -m pip install --upgrade pip` and `python -m pip install -e ".[dev]"` (exit 0)
- [ ] `python -m ruff check --no-cache src tests scripts` (exit 0)
- [ ] `python -m mypy src scripts` (exit 0)
- [ ] `python3 scripts/check_allowlist_exceptions.py` (exit 0)
- [ ] `python3 scripts/check_ruff_allowlist.py` (exit 0)
- [ ] `python3 scripts/check_doc_code_drift.py` (exit 0)
- [ ] `python -m pytest -q -m "not needs_network and not needs_gpu and not needs_models and not needs_ocr_extras" --tb=short` (exit 0)
- [ ] `PYTHONPATH=src packet eval --dir ${TMPDIR:-/tmp}/packet-eval-local` prints `GATE PASS` with `set -o pipefail` and tee (exit 0)
- [ ] `.cursor/skills/verify-packet/control-packet ci-headless` after `launch` + `env` (exit 0)
