#!/usr/bin/env python3
"""Every ruff ignore needs an exception plus a registered allowlist row (GMA-762).

Reads ``ignore``, ``extend-ignore``, ``per-file-ignores``, and
``extend-per-file-ignores`` from ``[tool.ruff.lint]`` in pyproject.toml;
the ``extend-*`` tables count the same as their base tables. Each ignored
rule code needs BOTH an unexpired ``kind == "lint"``, ``tool == "ruff"``
exception in allowlist-exceptions.json (``path`` equal to the ignore
pattern or ``"pyproject.toml"``, approved-by morgan or tom) AND a
``registered_allowlists`` row with the same id, ``path == "pyproject.toml"``,
and ``symbol == "<rule-code>"``. Zero ignores pass with an empty registry.
Approver and expiry rules come from check_allowlist_exceptions (GMA-761).
Stdlib only.

Exit codes: 0 pass, 1 findings, 2 usage error (bad CLI, missing or invalid
pyproject/registry, or wrong registry shape).
"""

from __future__ import annotations

import sys
import tomllib
from datetime import date
from pathlib import Path

# Direct CLI use (python3 scripts/check_ruff_allowlist.py) puts only scripts/
# on sys.path; the repo root must be importable for the shared GMA-761 helpers.
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.check_allowlist_exceptions import (  # noqa: E402 — repo-root insert above must run first
    ALLOWED_APPROVERS,
    build_registry_parser,
    is_expired,
    load_registry,
    parse_iso_date,
    resolve_today,
)


def _ruff_lint(pyproject: Path) -> dict | None:
    """The ``[tool.ruff.lint]`` table, or None (printed to stderr) on load error."""
    if not pyproject.is_file():
        print(f"pyproject not found: {pyproject}", file=sys.stderr)
        return None
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError) as exc:
        print(f"pyproject is not valid TOML: {exc}", file=sys.stderr)
        return None
    lint = data.get("tool", {}).get("ruff", {}).get("lint", {})
    if not isinstance(lint, dict):
        print("tool.ruff.lint must be a table", file=sys.stderr)
        return None
    return lint


def _rule_codes(value: object, where: str) -> tuple[list[str], list[str]]:
    """Rule codes from one ignore value: a list of codes, or a single code string."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(code, str) and code.strip() for code in value):
        return [], [f"{where} must be a rule code or a list of rule codes"]
    return [code.strip() for code in value], []


def _global_ignores(lint: dict, key: str, ignored: dict[str, list[str]]) -> list[str]:
    """Merge one global ignore table (``ignore`` or ``extend-ignore``) under pyproject.toml."""
    codes, findings = _rule_codes(lint.get(key, []), f"tool.ruff.lint.{key}")
    if codes:
        ignored.setdefault("pyproject.toml", []).extend(codes)
    return findings


def _per_file_ignores(lint: dict, key: str, ignored: dict[str, list[str]]) -> list[str]:
    """Merge one per-file ignore table (``per-file-ignores`` or its ``extend-*`` twin)."""
    table = lint.get(key, {})
    if not isinstance(table, dict):
        return [f"tool.ruff.lint.{key} must be a table"]
    findings: list[str] = []
    for pattern, value in table.items():
        codes, errors = _rule_codes(value, f'tool.ruff.lint.{key}["{pattern}"]')
        findings.extend(errors)
        if codes:
            ignored.setdefault(pattern, []).extend(codes)
    return findings


def _lint_ignores(lint: dict) -> tuple[dict[str, list[str]], list[str]]:
    """Ignored codes keyed by the exception path that must cover them."""
    ignored: dict[str, list[str]] = {}
    findings: list[str] = []
    for key in ("ignore", "extend-ignore"):
        findings.extend(_global_ignores(lint, key, ignored))
    for key in ("per-file-ignores", "extend-per-file-ignores"):
        findings.extend(_per_file_ignores(lint, key, ignored))
    return ignored, findings


def _path_matches(path: object, pattern: str) -> bool:
    """Exact pattern match; a pyproject.toml exception also covers per-file patterns."""
    if path == pattern:
        return True
    return pattern != "pyproject.toml" and path == "pyproject.toml"


def _is_active_approval(entry: dict, today: date) -> bool:
    """Allowed approver plus a valid, unexpired until date."""
    approver = entry.get("approved-by")
    if not isinstance(approver, str) or approver.lower() not in ALLOWED_APPROVERS:
        return False
    until = parse_iso_date(entry.get("until"))
    return until is not None and not is_expired(entry, today)


def _active_exceptions(entries: list[dict], pattern: str, today: date) -> list[dict]:
    """Unexpired lint/ruff exceptions whose path covers one ignore pattern."""
    active: list[dict] = []
    for entry in entries:
        if entry.get("tool") != "ruff" or entry.get("kind") != "lint":
            continue
        if _path_matches(entry.get("path"), pattern) and _is_active_approval(entry, today):
            active.append(entry)
    return active


def _registered_covers(row: object, code: str, exception_ids: set[str]) -> bool:
    """One registered allowlist row pins one rule code back to an exception id."""
    if not isinstance(row, dict):
        return False
    if row.get("path") != "pyproject.toml" or row.get("symbol") != code:
        return False
    return row.get("id") in exception_ids


def _code_findings(pattern: str, code: str, active: list[dict], rows: list[dict]) -> list[str]:
    """Findings for one ignored rule code: it needs an exception AND a registration."""
    if not active:
        return [
            f'ruff ignore "{code}" for "{pattern}" has no unexpired allowlist exception '
            f'(kind=lint, tool=ruff, path="{pattern}" or "pyproject.toml", approved-by morgan or tom)'
        ]
    exception_ids = {entry["id"] for entry in active if isinstance(entry.get("id"), str)}
    if not any(_registered_covers(row, code, exception_ids) for row in rows):
        return [
            f'ruff ignore "{code}" for "{pattern}" has no registered_allowlists row '
            f'(same id as the exception, path="pyproject.toml", symbol="{code}")'
        ]
    return []


def check_ruff_ignores(lint: dict, entries: list[dict], rows: list[dict], today: date) -> list[str]:
    """Findings for every ignored rule lacking a matching exception and registration."""
    ignored, findings = _lint_ignores(lint)
    for pattern, codes in ignored.items():
        active = _active_exceptions(entries, pattern, today)
        for code in codes:
            findings.extend(_code_findings(pattern, code, active, rows))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = build_registry_parser("Check ruff ignores against expiring allowlist exceptions (GMA-762).")
    parser.add_argument("--pyproject", type=Path, default=None, help="pyproject path (default: <root>/pyproject.toml)")
    args = parser.parse_args(argv)
    today = resolve_today(parser, args.today)

    pyproject = args.pyproject if args.pyproject is not None else args.root / "pyproject.toml"
    lint = _ruff_lint(pyproject)
    if lint is None:
        return 2
    registry_path = args.registry if args.registry is not None else args.root / "allowlist-exceptions.json"
    data = load_registry(registry_path)
    if data is None:
        return 2

    findings = check_ruff_ignores(lint, data.get("exceptions", []), data.get("registered_allowlists", []), today)
    if findings:
        for finding in findings:
            print(finding)
        return 1
    print("ruff-allowlist: OK (no unapproved ruff ignores)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
