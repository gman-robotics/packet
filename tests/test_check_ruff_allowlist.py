"""GMA-762/GMA-773 PR C: every ruff ignore needs an unexpired exception AND a registered allowlist row.

Registration tests carry over from GMA-762 with the hub argument order
(lint, entries, today, rows). The matrix tests cover plan section 7 rows
1-34 and 37-40 (rows 35, 36, 41, 42 are hub-only); fixtures call main(argv)
in process with a fixed --today and pin exact finding messages.
"""

from __future__ import annotations

import json
import os
import tomllib
from datetime import date
from pathlib import Path

import pytest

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
    assert check_ruff_ignores(lint, [], TODAY, []) == []


def test_no_lint_keys_at_all_pass():
    assert check_ruff_ignores({}, [], TODAY, []) == []


def test_global_ignore_without_exception_fails():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [], TODAY, [])
    assert len(findings) == 1
    assert "no unexpired allowlist exception" in findings[0]


def test_global_ignore_with_exception_but_no_row_fails():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry()], TODAY, [])
    assert len(findings) == 1
    assert "no registered_allowlists row" in findings[0]


def test_global_ignore_with_exception_and_row_passes():
    assert check_ruff_ignores({"ignore": ["E501"]}, [_entry()], TODAY, [_row()]) == []


def test_row_symbol_must_equal_rule_code():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry()], TODAY, [_row(symbol="E502")])
    assert any("no registered_allowlists row" in finding for finding in findings)


def test_row_path_must_be_pyproject():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry()], TODAY, [_row(path="src/packet/cli.py")])
    assert any("no registered_allowlists row" in finding for finding in findings)


def test_row_id_must_match_exception_id():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry()], TODAY, [_row(id="other-id")])
    assert any("no registered_allowlists row" in finding for finding in findings)


def test_expired_exception_fails_even_with_row():
    entries = [_entry(until="2026-12-22")]
    findings = check_ruff_ignores({"ignore": ["E501"]}, entries, TODAY, [_row()])
    assert any("no unexpired allowlist exception" in finding for finding in findings)


def test_bad_approver_fails():
    entries = [_entry(**{"approved-by": "someone"})]
    findings = check_ruff_ignores({"ignore": ["E501"]}, entries, TODAY, [_row()])
    assert any("no unexpired allowlist exception" in finding for finding in findings)


def test_wrong_tool_or_kind_fails():
    for overrides in ({"tool": "mypy"}, {"kind": "test"}):
        findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry(**overrides)], TODAY, [_row()])
        assert any("no unexpired allowlist exception" in finding for finding in findings)


def test_extend_ignore_counts_like_ignore():
    findings = check_ruff_ignores({"extend-ignore": ["B008"]}, [], TODAY, [])
    assert any('"B008"' in finding for finding in findings)


def test_extend_ignore_passes_with_exception_and_row():
    lint = {"extend-ignore": ["B008"]}
    assert check_ruff_ignores(lint, [_entry()], TODAY, [_row(symbol="B008")]) == []


def test_per_file_pattern_matches_exact_path_exception():
    lint = {"per-file-ignores": {"tests/*.py": ["E501"]}}
    entries = [_entry(path="tests/*.py")]
    assert check_ruff_ignores(lint, entries, TODAY, [_row()]) == []


def test_pyproject_exception_covers_per_file_patterns():
    lint = {"per-file-ignores": {"tests/*.py": ["E501"]}}
    assert check_ruff_ignores(lint, [_entry()], TODAY, [_row()]) == []


def test_unrelated_path_exception_does_not_cover_per_file_pattern():
    lint = {"per-file-ignores": {"tests/*.py": ["E501"]}}
    entries = [_entry(path="src/*.py")]
    findings = check_ruff_ignores(lint, entries, TODAY, [_row()])
    assert any("no unexpired allowlist exception" in finding for finding in findings)


def test_extend_per_file_ignores_counts_like_per_file_ignores():
    lint = {"extend-per-file-ignores": {"tests/*.py": ["E501"]}}
    findings = check_ruff_ignores(lint, [], TODAY, [])
    assert any('"E501"' in finding and '"tests/*.py"' in finding for finding in findings)


def test_single_code_string_is_accepted():
    assert check_ruff_ignores({"ignore": "E501"}, [_entry()], TODAY, [_row()]) == []


def test_bad_ignore_value_reports_shape_finding():
    findings = check_ruff_ignores({"ignore": [123]}, [], TODAY, [])
    assert any("must be a rule code or a list of rule codes" in finding for finding in findings)


def test_bad_per_file_table_reports_shape_finding():
    findings = check_ruff_ignores({"per-file-ignores": ["E501"]}, [], TODAY, [])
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
    assert check_ruff_ignores(lint, registry["exceptions"], TODAY, registry["registered_allowlists"]) == []
    assert main(["--root", str(REPO), "--today", TODAY.isoformat()]) == 0


# --- GMA-773 PR C: plan section 7 matrix, packet rows 1-34 and 37-40 -------------

MATRIX_DAY = date(2026, 12, 26)
FUTURE = "2027-06-30"
PAST = "2026-01-01"
OK_LINE = "ruff-allowlist: OK (no unapproved ruff ignores)"


def _no_exception_message(code: str, pattern: str) -> str:
    return (
        f'ruff ignore "{code}" for "{pattern}" has no unexpired allowlist exception '
        f'(kind=lint, tool=ruff, path="{pattern}" or "pyproject.toml", approved-by morgan or tom)'
    )


def _no_row_message(code: str, pattern: str) -> str:
    return (
        f'ruff ignore "{code}" for "{pattern}" has no registered_allowlists row '
        f'(same id as the exception, path="pyproject.toml", symbol="{code}")'
    )


def _unmanaged_message(path: object) -> str:
    return (
        f'unmanaged ruff config "{path}": move the settings into the root pyproject.toml '
        f"[tool.ruff.lint], or record an approved exception"
    )


def _extend_message(path: object) -> str:
    return (
        f'ruff extend in "{path}": [tool.ruff] extend is not allowed; move the settings '
        f"into the root pyproject.toml [tool.ruff.lint], or record an approved exception"
    )


def _write_pyproject(root: Path, text: str, name: str = "pyproject.toml") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_registry(root: Path, exceptions: list[dict] | None = None, rows: list[dict] | None = None) -> None:
    data = {"version": 1, "exceptions": exceptions or [], "registered_allowlists": rows or []}
    (root / "allowlist-exceptions.json").write_text(json.dumps(data), encoding="utf-8")


def _run_gate(root: Path, *args: str) -> int:
    return main(["--root", str(root), "--today", MATRIX_DAY.isoformat(), *args])


@pytest.fixture
def gate_root(tmp_path: Path) -> Path:
    _write_pyproject(tmp_path, "[tool.ruff.lint]\n")
    _write_registry(tmp_path)
    return tmp_path


def test_row_01_no_ruff_keys_empty_registry_passes(tmp_path, capsys):
    _write_pyproject(tmp_path, "[project]\nname = 'x'\n")
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 0
    assert capsys.readouterr().out.strip() == OK_LINE


@pytest.mark.parametrize(
    ("section", "code", "pattern"),
    [
        ('[tool.ruff.lint]\nignore = ["E501"]\n', "E501", "pyproject.toml"),
        ('[tool.ruff.lint]\nextend-ignore = ["E501"]\n', "E501", "pyproject.toml"),
        ('[tool.ruff.lint.per-file-ignores]\n"scripts/*.py" = ["E501"]\n', "E501", "scripts/*.py"),
        ('[tool.ruff.lint.extend-per-file-ignores]\n"scripts/*.py" = ["E501"]\n', "E501", "scripts/*.py"),
    ],
    ids=["row_02_ignore", "row_03_extend_ignore", "row_04_per_file", "row_05_extend_per_file"],
)
def test_rows_02_to_05_lint_keys_uncovered_exit_1(tmp_path, capsys, section, code, pattern):
    _write_pyproject(tmp_path, section)
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 1
    assert _no_exception_message(code, pattern) in capsys.readouterr().out.strip().splitlines()


@pytest.mark.parametrize(
    ("section", "code", "pattern"),
    [
        ('[tool.ruff]\nignore = ["E501"]\n', "E501", "pyproject.toml"),
        ('[tool.ruff]\nextend-ignore = ["E501"]\n', "E501", "pyproject.toml"),
        ('[tool.ruff.per-file-ignores]\n"scripts/*.py" = ["E501"]\n', "E501", "scripts/*.py"),
        ('[tool.ruff.extend-per-file-ignores]\n"scripts/*.py" = ["E501"]\n', "E501", "scripts/*.py"),
    ],
    ids=["row_06_ignore", "row_07_extend_ignore", "row_08_per_file", "row_09_extend_per_file"],
)
def test_rows_06_to_09_top_level_keys_uncovered_exit_1(tmp_path, capsys, section, code, pattern):
    _write_pyproject(tmp_path, section)
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 1
    assert _no_exception_message(code, pattern) in capsys.readouterr().out.strip().splitlines()


def test_row_10_top_level_keys_covered_passes(tmp_path, capsys):
    _write_pyproject(
        tmp_path,
        '[tool.ruff]\nignore = ["E501"]\nextend-ignore = ["F401"]\n'
        '[tool.ruff.per-file-ignores]\n"scripts/*.py" = ["B008"]\n'
        '[tool.ruff.extend-per-file-ignores]\n"web/*.py" = ["BLE001"]\n',
    )
    _write_registry(
        tmp_path,
        [_entry(id="demo-ignore", until=FUTURE)],
        [_row(symbol=code) for code in ("E501", "F401", "B008", "BLE001")],
    )
    assert _run_gate(tmp_path) == 0
    assert capsys.readouterr().out.strip() == OK_LINE


def test_row_11_same_code_both_levels_covered_once_passes(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff]\nignore = ["E501"]\n[tool.ruff.lint]\nignore = ["E501"]\n')
    _write_registry(tmp_path, [_entry(until=FUTURE)], [_row()])
    assert _run_gate(tmp_path) == 0
    assert capsys.readouterr().out.strip() == OK_LINE


def test_same_code_both_levels_uncovered_reports_one_finding(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff]\nignore = ["E501"]\n[tool.ruff.lint]\nignore = ["E501"]\n')
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 1
    assert capsys.readouterr().out.strip().splitlines() == [_no_exception_message("E501", "pyproject.toml")]


@pytest.mark.parametrize("name", ["ruff.toml", ".ruff.toml"], ids=["row_12_ruff_toml", "row_13_dot_ruff_toml"])
def test_rows_12_13_root_ruff_configs_are_unmanaged(gate_root, capsys, name):
    path = gate_root / name
    path.write_text('[lint]\nignore = ["E501"]\n', encoding="utf-8")
    assert _run_gate(gate_root) == 1
    assert _unmanaged_message(path) in capsys.readouterr().out.strip().splitlines()


@pytest.mark.parametrize("name", ["ruff.toml", ".ruff.toml"], ids=["row_14_ruff_toml", "row_15_dot_ruff_toml"])
def test_rows_14_15_nested_ruff_configs_are_unmanaged(gate_root, capsys, name):
    pkg = gate_root / "pkg"
    pkg.mkdir()
    path = pkg / name
    path.write_text('[lint]\nignore = ["E501"]\n', encoding="utf-8")
    assert _run_gate(gate_root) == 1
    assert _unmanaged_message(path) in capsys.readouterr().out.strip().splitlines()


def test_row_16_nested_pyproject_with_tool_ruff_is_unmanaged(gate_root, capsys):
    path = _write_pyproject(gate_root, '[tool.ruff.lint]\nignore = ["E501"]\n', name="pkg/pyproject.toml")
    assert _run_gate(gate_root) == 1
    assert _unmanaged_message(path) in capsys.readouterr().out.strip().splitlines()


def test_row_17_nested_pyproject_without_tool_ruff_passes(gate_root, capsys):
    _write_pyproject(gate_root, "[project]\nname = 'x'\n", name="pkg/pyproject.toml")
    assert _run_gate(gate_root) == 0
    assert capsys.readouterr().out.strip() == OK_LINE


@pytest.mark.parametrize(
    "skip",
    [".git", ".venv", "venv", "node_modules", ".ruff_cache", ".mypy_cache", ".pytest_cache", "__pycache__"],
)
def test_row_18_ruff_toml_inside_skipped_dirs_passes(gate_root, capsys, skip):
    directory = gate_root / skip
    directory.mkdir()
    (directory / "ruff.toml").write_text('[lint]\nignore = ["E501"]\n', encoding="utf-8")
    assert _run_gate(gate_root) == 0
    assert capsys.readouterr().out.strip() == OK_LINE


@pytest.mark.parametrize("value", ['"base.toml"', '""'], ids=["row_19_extend_string", "row_20_extend_empty_string"])
def test_rows_19_20_extend_values_exit_1(tmp_path, capsys, value):
    path = _write_pyproject(tmp_path, f"[tool.ruff]\nextend = {value}\n")
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 1
    assert _extend_message(path) in capsys.readouterr().out.strip().splitlines()


def test_row_21_top_level_bad_shape_names_the_top_table(tmp_path, capsys):
    _write_pyproject(tmp_path, "[tool.ruff]\nignore = 5\n")
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert "tool.ruff.ignore must be a rule code or a list of rule codes" in lines


def test_row_22_tool_ruff_not_a_table_exits_2(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool]\nruff = "x"\n')
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 2
    assert "tool.ruff must be a table" in capsys.readouterr().err


def test_row_23_missing_root_pyproject_exits_2(tmp_path, capsys):
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 2
    assert "pyproject not found" in capsys.readouterr().err


def test_row_24_invalid_root_toml_exits_2(tmp_path, capsys):
    _write_pyproject(tmp_path, "[tool.ruff\n")
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 2
    assert "not valid TOML" in capsys.readouterr().err


def test_row_25_missing_registry_exits_2(tmp_path, capsys):
    _write_pyproject(tmp_path, "[tool.ruff.lint]\n")
    assert _run_gate(tmp_path) == 2
    assert "registry not found" in capsys.readouterr().err


def test_row_26_nested_invalid_pyproject_fails_closed(gate_root, capsys):
    path = _write_pyproject(gate_root, "[tool.ruff\n", name="pkg/pyproject.toml")
    assert _run_gate(gate_root) == 1
    assert _unmanaged_message(path) in capsys.readouterr().out.strip().splitlines()


def test_row_27_expired_exception_for_top_level_ignore_exit_1(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff]\nignore = ["E501"]\n')
    _write_registry(tmp_path, [_entry(until=PAST)], [_row()])
    assert _run_gate(tmp_path) == 1
    assert _no_exception_message("E501", "pyproject.toml") in capsys.readouterr().out.strip().splitlines()


def test_row_28_real_repo_root_exits_0(capsys):
    assert main(["--root", str(REPO), "--today", MATRIX_DAY.isoformat()]) == 0
    assert capsys.readouterr().out.strip() == OK_LINE


@pytest.mark.parametrize("name", ["ruff.toml", ".ruff.toml"])
def test_row_29_symlink_named_ruff_toml_is_unmanaged(gate_root, capsys, name):
    target = gate_root / "base.toml"
    target.write_text('[lint]\nignore = ["E501"]\n', encoding="utf-8")
    link = gate_root / name
    os.symlink(target, link)
    assert _run_gate(gate_root) == 1
    assert _unmanaged_message(link) in capsys.readouterr().out.strip().splitlines()


@pytest.mark.parametrize("bad", ["2026-02-30", "nope", ""])
def test_row_30_bad_today_exits_2(gate_root, bad):
    with pytest.raises(SystemExit) as excinfo:
        main(["--root", str(gate_root), "--today", bad])
    assert excinfo.value.code == 2


def test_row_31_pyproject_option_without_root_passes(tmp_path, capsys):
    pyproject = _write_pyproject(tmp_path, '[tool.ruff.lint]\nignore = ["E501"]\n', name="custom.toml")
    registry = tmp_path / "custom.json"
    registry.write_text(
        json.dumps({"exceptions": [_entry(until=FUTURE)], "registered_allowlists": [_row()]}), encoding="utf-8"
    )
    code = main(["--pyproject", str(pyproject), "--registry", str(registry), "--today", MATRIX_DAY.isoformat()])
    assert code == 0
    assert capsys.readouterr().out.strip() == OK_LINE


def test_row_32_ruff_toml_in_venv2_is_not_skipped(gate_root, capsys):
    directory = gate_root / "venv2"
    directory.mkdir()
    path = directory / "ruff.toml"
    path.write_text('[lint]\nignore = ["E501"]\n', encoding="utf-8")
    assert _run_gate(gate_root) == 1
    assert _unmanaged_message(path) in capsys.readouterr().out.strip().splitlines()


def test_row_33_top_level_ignore_plus_empty_lint_ignore_exit_1(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff]\nignore = ["E501"]\n[tool.ruff.lint]\nignore = []\n')
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 1
    assert _no_exception_message("E501", "pyproject.toml") in capsys.readouterr().out.strip().splitlines()


def test_row_34_top_level_ignore_with_exception_but_no_row_exit_1(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff]\nignore = ["E501"]\n')
    _write_registry(tmp_path, [_entry(until=FUTURE)])
    assert _run_gate(tmp_path) == 1
    assert _no_row_message("E501", "pyproject.toml") in capsys.readouterr().out.strip().splitlines()


def test_row_37_lint_not_a_table_exits_2(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff]\nlint = "x"\n')
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 2
    assert "tool.ruff.lint must be a table" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["5", '["base.toml"]', "true"])
def test_row_38_extend_non_string_is_a_finding(tmp_path, capsys, value):
    path = _write_pyproject(tmp_path, f"[tool.ruff]\nextend = {value}\n")
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 1
    assert _extend_message(path) in capsys.readouterr().out.strip().splitlines()


def test_row_39_broken_symlink_named_ruff_toml_is_unmanaged(gate_root, capsys):
    link = gate_root / "ruff.toml"
    os.symlink(gate_root / "does-not-exist.toml", link)
    assert _run_gate(gate_root) == 1
    assert _unmanaged_message(link) in capsys.readouterr().out.strip().splitlines()


def test_row_40_pyproject_option_file_with_extend_is_a_finding(tmp_path, capsys):
    path = _write_pyproject(tmp_path, '[tool.ruff]\nextend = "base.toml"\n', name="custom.toml")
    _write_registry(tmp_path)
    assert main(["--pyproject", str(path), "--root", str(tmp_path), "--today", MATRIX_DAY.isoformat()]) == 1
    assert _extend_message(path) in capsys.readouterr().out.strip().splitlines()


@pytest.mark.parametrize(
    ("section", "code", "pattern"),
    [
        ('[tool.ruff]\nignore = ["E501"]\n', "E501", "pyproject.toml"),
        ('[tool.ruff]\nextend-ignore = ["E501"]\n', "E501", "pyproject.toml"),
        ('[tool.ruff.per-file-ignores]\n"scripts/*.py" = ["E501"]\n', "E501", "scripts/*.py"),
        ('[tool.ruff.extend-per-file-ignores]\n"scripts/*.py" = ["E501"]\n', "E501", "scripts/*.py"),
    ],
    ids=["row_06_ignore", "row_07_extend_ignore", "row_08_per_file", "row_09_extend_per_file"],
)
def test_rows_06_to_09_top_level_exception_without_row_exit_1(tmp_path, capsys, section, code, pattern):
    _write_pyproject(tmp_path, section)
    _write_registry(tmp_path, [_entry(until=FUTURE)])
    assert _run_gate(tmp_path) == 1
    assert _no_row_message(code, pattern) in capsys.readouterr().out.strip().splitlines()


def test_lint_level_ignore_with_exception_but_no_row_exit_1(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff.lint]\nignore = ["E501"]\n')
    _write_registry(tmp_path, [_entry(until=FUTURE)])
    assert _run_gate(tmp_path) == 1
    assert _no_row_message("E501", "pyproject.toml") in capsys.readouterr().out.strip().splitlines()


def test_lint_level_ignore_with_exception_and_row_passes(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff.lint]\nignore = ["E501"]\n')
    _write_registry(tmp_path, [_entry(until=FUTURE)], [_row()])
    assert _run_gate(tmp_path) == 0
    assert capsys.readouterr().out.strip() == OK_LINE


def test_missing_registered_allowlists_key_fails_closed(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff.lint]\nignore = ["E501"]\n')
    (tmp_path / "allowlist-exceptions.json").write_text(
        json.dumps({"exceptions": [_entry(until=FUTURE)]}), encoding="utf-8"
    )
    assert _run_gate(tmp_path) == 1
    assert _no_row_message("E501", "pyproject.toml") in capsys.readouterr().out.strip().splitlines()


def test_until_equals_today_is_still_covered(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff.lint]\nignore = ["E501"]\n')
    _write_registry(tmp_path, [_entry(until=MATRIX_DAY.isoformat())], [_row()])
    assert _run_gate(tmp_path) == 0
    assert capsys.readouterr().out.strip() == OK_LINE


def test_top_level_per_file_bad_shape_names_the_top_table(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff]\nper-file-ignores = ["x"]\n')
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 1
    assert "tool.ruff.per-file-ignores must be a table" in capsys.readouterr().out.strip().splitlines()


def test_top_level_extend_per_file_bad_value_names_the_top_table(tmp_path, capsys):
    _write_pyproject(tmp_path, '[tool.ruff.extend-per-file-ignores]\n"a.py" = [1]\n')
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 1
    assert (
        'tool.ruff.extend-per-file-ignores["a.py"] must be a rule code or a list of rule codes'
        in capsys.readouterr().out.strip().splitlines()
    )


def test_directory_symlinks_are_not_followed(tmp_path, capsys):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "ruff.toml").write_text('[lint]\nignore = ["E501"]\n', encoding="utf-8")
    walk_root = tmp_path / "repo"
    walk_root.mkdir()
    _write_pyproject(walk_root, "[tool.ruff.lint]\n")
    _write_registry(walk_root)
    os.symlink(outside, walk_root / "linked")
    assert _run_gate(walk_root) == 0
    assert capsys.readouterr().out.strip() == OK_LINE


def test_lint_level_extend_key_is_not_the_extend_finding(tmp_path, capsys):
    # ruff itself rejects [tool.ruff.lint] extend; the gate only reads [tool.ruff] extend.
    _write_pyproject(tmp_path, '[tool.ruff.lint]\nextend = "base.toml"\n')
    _write_registry(tmp_path)
    assert _run_gate(tmp_path) == 0
    assert capsys.readouterr().out.strip() == OK_LINE


def test_pyproject_option_walk_root_is_its_directory(tmp_path, capsys):
    directory = tmp_path / "cfg"
    directory.mkdir()
    pyproject = _write_pyproject(directory, "[tool.ruff.lint]\n", name="custom.toml")
    _write_registry(directory)
    stray = directory / "ruff.toml"
    stray.write_text('[lint]\nignore = ["E501"]\n', encoding="utf-8")
    assert main(["--pyproject", str(pyproject), "--today", MATRIX_DAY.isoformat()]) == 1
    assert _unmanaged_message(stray) in capsys.readouterr().out.strip().splitlines()


def test_explicit_root_overrides_the_pyproject_directory_for_the_walk(tmp_path, capsys):
    walk_root = tmp_path / "repo"
    walk_root.mkdir()
    _write_registry(walk_root)
    pyproject = _write_pyproject(tmp_path, "[tool.ruff.lint]\n", name="elsewhere/custom.toml")
    stray = tmp_path / "ruff.toml"
    stray.write_text('[lint]\nignore = ["E501"]\n', encoding="utf-8")
    code = main(["--root", str(walk_root), "--pyproject", str(pyproject), "--today", MATRIX_DAY.isoformat()])
    assert code == 0
    assert capsys.readouterr().out.strip() == OK_LINE


def test_non_dict_row_does_not_cover():
    findings = check_ruff_ignores({"ignore": ["E501"]}, [_entry(until=FUTURE)], MATRIX_DAY, ["not-a-dict"])
    assert findings == [_no_row_message("E501", "pyproject.toml")]
