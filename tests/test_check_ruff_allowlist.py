"""GMA-762: every ruff ignore needs an unexpired exception AND a registered allowlist row."""

from __future__ import annotations

import json
import tomllib
from datetime import date
from pathlib import Path

from scripts.check_ruff_allowlist import check_ruff_ignores, main

TODAY = date(2026, 12, 23)
REPO = Path(__file__).resolve().parents[1]


def _entry(**overrides: object) -> dict:
    entry = {
        "id": "demo-ignore",
        "kind": "lint",
        "tool": "ruff",
        "path": "pyproject.toml",
        "reason": "demo reason",
        "approved-by": "tom",
        "until": "2027-06-30",
    }
    entry.update(overrides)
    return entry


def _row(**overrides: object) -> dict:
    row = {"id": "demo-ignore", "path": "pyproject.toml", "symbol": "E501"}
    row.update(overrides)
    return row


def _setup(tmp_path: Path, lint_toml: str, data: dict) -> list[str]:
    (tmp_path / "pyproject.toml").write_text(f"[tool.ruff.lint]\n{lint_toml}\n", encoding="utf-8")
    (tmp_path / "allowlist-exceptions.json").write_text(json.dumps(data), encoding="utf-8")
    return ["--root", str(tmp_path), "--today", TODAY.isoformat()]


def test_empty_ignores_with_empty_registry_pass():
    lint = {"select": ["E", "F"], "ignore": [], "per-file-ignores": {}}
    assert check_ruff_ignores(lint, [], [], TODAY) == []


def test_no_lint_keys_at_all_pass():
    assert check_ruff_ignores({}, [], [], TODAY) == []


def test_global_ignore_without_exception_fails():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [], [], TODAY)
    assert len(findings) == 1
    assert "no unexpired allowlist exception" in findings[0]


def test_global_ignore_with_exception_but_no_row_fails():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry()], [], TODAY)
    assert len(findings) == 1
    assert "no registered_allowlists row" in findings[0]


def test_global_ignore_with_exception_and_row_passes():
    assert check_ruff_ignores({"ignore": ["E501"]}, [_entry()], [_row()], TODAY) == []


def test_row_symbol_must_equal_rule_code():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry()], [_row(symbol="E502")], TODAY)
    assert any("no registered_allowlists row" in finding for finding in findings)


def test_row_path_must_be_pyproject():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry()], [_row(path="src/packet/cli.py")], TODAY)
    assert any("no registered_allowlists row" in finding for finding in findings)


def test_row_id_must_match_exception_id():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry()], [_row(id="other-id")], TODAY)
    assert any("no registered_allowlists row" in finding for finding in findings)


def test_expired_exception_fails_even_with_row():
    entries = [_entry(until="2026-12-22")]
    findings = check_ruff_ignores({"ignore": ["E501"]}, entries, [_row()], TODAY)
    assert any("no unexpired allowlist exception" in finding for finding in findings)


def test_bad_approver_fails():
    entries = [_entry(**{"approved-by": "someone"})]
    findings = check_ruff_ignores({"ignore": ["E501"]}, entries, [_row()], TODAY)
    assert any("no unexpired allowlist exception" in finding for finding in findings)


def test_wrong_tool_or_kind_fails():
    for overrides in ({"tool": "mypy"}, {"kind": "test"}):
        findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry(**overrides)], [_row()], TODAY)
        assert any("no unexpired allowlist exception" in finding for finding in findings)


def test_extend_ignore_counts_like_ignore():
    findings = check_ruff_ignores({"extend-ignore": ["B008"]}, [], [], TODAY)
    assert any('"B008"' in finding for finding in findings)


def test_extend_ignore_passes_with_exception_and_row():
    lint = {"extend-ignore": ["B008"]}
    assert check_ruff_ignores(lint, [_entry()], [_row(symbol="B008")], TODAY) == []


def test_per_file_pattern_matches_exact_path_exception():
    lint = {"per-file-ignores": {"tests/*.py": ["E501"]}}
    entries = [_entry(path="tests/*.py")]
    assert check_ruff_ignores(lint, entries, [_row()], TODAY) == []


def test_pyproject_exception_covers_per_file_patterns():
    lint = {"per-file-ignores": {"tests/*.py": ["E501"]}}
    assert check_ruff_ignores(lint, [_entry()], [_row()], TODAY) == []


def test_unrelated_path_exception_does_not_cover_per_file_pattern():
    lint = {"per-file-ignores": {"tests/*.py": ["E501"]}}
    entries = [_entry(path="src/*.py")]
    findings = check_ruff_ignores(lint, entries, [_row()], TODAY)
    assert any("no unexpired allowlist exception" in finding for finding in findings)


def test_extend_per_file_ignores_counts_like_per_file_ignores():
    lint = {"extend-per-file-ignores": {"tests/*.py": ["E501"]}}
    findings = check_ruff_ignores(lint, [], [], TODAY)
    assert any('"E501"' in finding and '"tests/*.py"' in finding for finding in findings)


def test_single_code_string_is_accepted():
    assert check_ruff_ignores({"ignore": "E501"}, [_entry()], [_row()], TODAY) == []


def test_bad_ignore_value_reports_shape_finding():
    findings = check_ruff_ignores({"ignore": [123]}, [], [], TODAY)
    assert any("must be a rule code or a list of rule codes" in finding for finding in findings)


def test_bad_per_file_table_reports_shape_finding():
    findings = check_ruff_ignores({"per-file-ignores": ["E501"]}, [], [], TODAY)
    assert any("must be a table" in finding for finding in findings)


def test_main_empty_config_exits_0(tmp_path, capsys):
    argv = _setup(tmp_path, 'ignore = []\nper-file-ignores = {}', {"exceptions": [], "registered_allowlists": []})
    assert main(argv) == 0
    assert "ruff-allowlist: OK" in capsys.readouterr().out


def test_main_unregistered_ignore_exits_1(tmp_path):
    argv = _setup(tmp_path, 'ignore = ["E501"]', {"exceptions": [], "registered_allowlists": []})
    assert main(argv) == 1


def test_main_exception_without_row_exits_1(tmp_path):
    data = {"exceptions": [_entry()], "registered_allowlists": []}
    argv = _setup(tmp_path, 'ignore = ["E501"]', data)
    assert main(argv) == 1


def test_main_exception_and_row_exit_0(tmp_path):
    data = {"exceptions": [_entry()], "registered_allowlists": [_row()]}
    argv = _setup(tmp_path, 'ignore = ["E501"]', data)
    assert main(argv) == 0


def test_main_missing_pyproject_exits_2(tmp_path, capsys):
    (tmp_path / "allowlist-exceptions.json").write_text('{"exceptions": []}', encoding="utf-8")
    assert main(["--root", str(tmp_path), "--today", TODAY.isoformat()]) == 2
    assert "pyproject not found" in capsys.readouterr().err


def test_main_invalid_toml_exits_2(tmp_path, capsys):
    (tmp_path / "pyproject.toml").write_text("[tool.ruff.lint\n", encoding="utf-8")
    assert main(["--root", str(tmp_path), "--today", TODAY.isoformat()]) == 2
    assert "not valid TOML" in capsys.readouterr().err


def test_main_missing_registry_exits_2(tmp_path, capsys):
    (tmp_path / "pyproject.toml").write_text("[tool.ruff.lint]\nignore = []\n", encoding="utf-8")
    assert main(["--root", str(tmp_path), "--today", TODAY.isoformat()]) == 2
    assert "registry not found" in capsys.readouterr().err


def test_repo_pyproject_has_zero_ignores_and_passes():
    cfg = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    lint = cfg["tool"]["ruff"]["lint"]
    registry = json.loads((REPO / "allowlist-exceptions.json").read_text(encoding="utf-8"))
    assert check_ruff_ignores(lint, registry["exceptions"], registry["registered_allowlists"], TODAY) == []
    assert main(["--root", str(REPO), "--today", TODAY.isoformat()]) == 0
