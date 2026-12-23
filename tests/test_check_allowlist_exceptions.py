"""GMA-761: allowlist exceptions need approval metadata and an unexpired until date."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from scripts.check_allowlist_exceptions import check_registry, main, parse_iso_date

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


def _registry(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "allowlist-exceptions.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_parse_iso_date_requires_exact_shape():
    assert parse_iso_date("2027-06-30") == date(2027, 6, 30)
    assert parse_iso_date("2027-6-30") is None
    assert parse_iso_date("2027-02-30") is None
    assert parse_iso_date(20270630) is None
    assert parse_iso_date(None) is None


def test_valid_entry_passes():
    data = {"version": 1, "exceptions": [_entry()], "registered_allowlists": []}
    assert check_registry(data, REPO, TODAY) == []


def test_empty_registry_passes():
    data = {"version": 1, "exceptions": [], "registered_allowlists": []}
    assert check_registry(data, REPO, TODAY) == []


def test_expired_entry_reports_expired_only():
    data = {"exceptions": [_entry(until="2026-12-22", **{"approved-by": "nobody"})]}
    findings = check_registry(data, REPO, TODAY)
    assert len(findings) == 1
    assert "expired" in findings[0]


def test_until_today_is_not_expired():
    data = {"exceptions": [_entry(until=TODAY.isoformat())]}
    assert check_registry(data, REPO, TODAY) == []


def test_missing_metadata_fails():
    entry = _entry()
    del entry["approved-by"]
    del entry["until"]
    del entry["reason"]
    findings = check_registry({"exceptions": [entry]}, REPO, TODAY)
    joined = "\n".join(findings)
    assert "missing approved-by" in joined
    assert "missing until" in joined
    assert "missing reason" in joined


def test_bad_approver_fails():
    findings = check_registry({"exceptions": [_entry(**{"approved-by": "someone"})]}, REPO, TODAY)
    assert any("approved-by must be morgan or tom" in finding for finding in findings)


def test_morgan_approves_case_insensitively():
    data = {"exceptions": [_entry(**{"approved-by": "Morgan"})]}
    assert check_registry(data, REPO, TODAY) == []


def test_bad_kind_fails():
    findings = check_registry({"exceptions": [_entry(kind="style")]}, REPO, TODAY)
    assert any("kind must be lint, test, or ci" in finding for finding in findings)


def test_bad_id_fails():
    findings = check_registry({"exceptions": [_entry(id="Bad_ID")]}, REPO, TODAY)
    assert any("id must match" in finding for finding in findings)


def test_duplicate_ids_fail():
    data = {"exceptions": [_entry(), _entry()]}
    findings = check_registry(data, REPO, TODAY)
    assert any('duplicate id "demo-ignore"' in finding for finding in findings)


def test_registered_row_needs_exception_entry(tmp_path):
    (tmp_path / "pyproject.toml").write_text('ignore = ["E501"]\n', encoding="utf-8")
    row = {"id": "orphan-row", "path": "pyproject.toml", "symbol": "E501"}
    data = {"exceptions": [], "registered_allowlists": [row]}
    findings = check_registry(data, tmp_path, TODAY)
    assert any("has no exception entry" in finding for finding in findings)


def test_registered_row_symbol_must_exist(tmp_path):
    (tmp_path / "pyproject.toml").write_text("line-length = 120\n", encoding="utf-8")
    row = {"id": "demo-ignore", "path": "pyproject.toml", "symbol": "E501"}
    data = {"exceptions": [_entry()], "registered_allowlists": [row]}
    findings = check_registry(data, tmp_path, TODAY)
    assert any("path or symbol not found" in finding for finding in findings)


def test_registered_row_matching_symbol_passes(tmp_path):
    (tmp_path / "pyproject.toml").write_text('ignore = ["E501"]\n', encoding="utf-8")
    row = {"id": "demo-ignore", "path": "pyproject.toml", "symbol": "E501"}
    data = {"exceptions": [_entry()], "registered_allowlists": [row]}
    assert check_registry(data, tmp_path, TODAY) == []


def test_main_missing_registry_exits_2(tmp_path, capsys):
    assert main(["--root", str(tmp_path), "--today", TODAY.isoformat()]) == 2
    assert "registry not found" in capsys.readouterr().err


def test_main_invalid_json_exits_2(tmp_path, capsys):
    path = tmp_path / "allowlist-exceptions.json"
    path.write_text("{not json", encoding="utf-8")
    assert main(["--registry", str(path), "--today", TODAY.isoformat()]) == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_main_non_object_registry_exits_2(tmp_path, capsys):
    path = _registry(tmp_path, ["not", "an", "object"])
    assert main(["--registry", str(path), "--today", TODAY.isoformat()]) == 2
    assert "must be an object" in capsys.readouterr().err


def test_main_bad_rows_shape_exits_2(tmp_path, capsys):
    path = _registry(tmp_path, {"exceptions": "nope"})
    assert main(["--registry", str(path), "--today", TODAY.isoformat()]) == 2
    assert "must be a list of objects" in capsys.readouterr().err


def test_main_registered_row_missing_fields_exits_2(tmp_path, capsys):
    path = _registry(tmp_path, {"registered_allowlists": [{"id": "x", "path": "pyproject.toml"}]})
    assert main(["--registry", str(path), "--today", TODAY.isoformat()]) == 2
    assert "non-empty symbol" in capsys.readouterr().err


def test_main_findings_exit_1(tmp_path):
    path = _registry(tmp_path, {"exceptions": [_entry(until="2020-01-01")]})
    assert main(["--registry", str(path), "--today", TODAY.isoformat()]) == 1


def test_main_valid_registry_exits_0(tmp_path, capsys):
    path = _registry(tmp_path, {"version": 1, "exceptions": [], "registered_allowlists": []})
    assert main(["--registry", str(path), "--today", TODAY.isoformat()]) == 0
    assert "allowlist-exceptions: OK" in capsys.readouterr().out


def test_main_bad_today_exits_2(tmp_path):
    path = _registry(tmp_path, {"exceptions": []})
    try:
        main(["--registry", str(path), "--today", "tomorrow"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("bad --today must exit 2")


def test_repo_registry_is_empty_and_valid():
    data = json.loads((REPO / "allowlist-exceptions.json").read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["exceptions"] == []
    assert data["registered_allowlists"] == []
    assert check_registry(data, REPO, TODAY) == []
