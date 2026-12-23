# DEV-001: Editable install omits hatch force-include

Status: active
Owner: tom
Date: 2026-12-23
Scope: pyproject.toml, .github/workflows/ci.yml

## Intentional behavior

`[tool.hatch.build.targets.wheel]` in `pyproject.toml` sets only
`packages = ["src/packet"]`. There is no `force-include` entry for
`src/packet`. CI asserts that `import packet` resolves to the checkout under
`src/packet` with no `PYTHONPATH` set.

## Why

Hatch applies `force-include` to editable builds too. It copies a stale
`packet/` into site-packages that shadows the editable finder, so
`import packet` loads stale code (GMA-219). It also duplicates `packet/`
entries in normal wheels. `packages` alone maps `src/packet` correctly in
both wheel and editable builds.

## Do not revert

Do not add `force-include` for `src/packet`, and do not weaken the CI
editable-import assertion or the static check in the editable-install test.
An environment with a stale `site-packages/packet` copy is a broken install;
reinstall with `pip install -e ".[dev]"` from the repo root.

## Revisit when

Hatchling ships a wheel-only include mechanism that provably skips editable
builds, and both the wheel-duplicate test and the editable-import CI step
still pass with it.
