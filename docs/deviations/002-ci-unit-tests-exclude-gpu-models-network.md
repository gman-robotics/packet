# DEV-002: CI unit test suite excludes GPU, model, network, and OCR-extra markers

Status: active
Owner: tom
Date: 2026-12-23
Scope: pyproject.toml, .github/workflows/ci.yml

## Intentional behavior

The CI pytest step in `.github/workflows/ci.yml` runs with
`-m "not needs_network and not needs_gpu and not needs_models and not needs_ocr_extras"`.
The markers are declared in `[tool.pytest.ini_options]` in `pyproject.toml`
and enforced with `--strict-markers`. Marked tests exist and are runnable
locally; CI skips them by design.

## Why

GitHub-hosted runners have no GPU, no model weights, no OCR extras, and no
guaranteed network for model downloads. Running those tests in CI would
download gigabytes of weights or fail on missing hardware, making the unit
gate slow and flaky. The portable core (heuristics, layout, boundary,
assembly, decision backends with fakes) is fully covered without them.

## Do not revert

Do not drop the marker filter from the CI pytest command, and do not remove
markers from tests that need hardware, weights, network, or optional extras
to make them run in CI. Model quality is gated separately by the builtin
eval GATE step and the verify-packet headless smoke.

## Revisit when

CI gains a self-hosted GPU runner with cached weights and OCR extras, and a
separate opt-in job runs the marked suites without slowing the unit gate.
