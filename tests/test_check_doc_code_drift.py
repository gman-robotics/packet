"""GMA-763: docs and skill templates must reference repo paths that exist."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.check_doc_code_drift import DEFAULT_EXCLUDES, check_repo, iter_markdown_files, main, scan_file

REPO = Path(__file__).resolve().parents[1]


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_clean_repo_passes(tmp_path):
    _write(tmp_path, "src/packet/cli.py", "x = 1\n")
    _write(tmp_path, "README.md", "Entry point: `src/packet/cli.py`.\n")
    assert check_repo(tmp_path, DEFAULT_EXCLUDES) == []


def test_missing_inline_code_path_is_reported(tmp_path):
    md = _write(tmp_path, "README.md", "Entry point: `src/packet/missing.py`.\n")
    findings = scan_file(md, tmp_path)
    assert len(findings) == 1
    assert findings[0].file == "README.md"
    assert findings[0].line == 1
    assert findings[0].ref == "src/packet/missing.py"


def test_missing_markdown_link_is_reported(tmp_path):
    md = _write(tmp_path, "docs/guide.md", "See [the eval doc](EVAL.md).\n")
    findings = scan_file(md, tmp_path)
    assert [finding.ref for finding in findings] == ["EVAL.md"]


def test_existing_relative_link_passes(tmp_path):
    _write(tmp_path, "docs/EVAL.md", "eval\n")
    md = _write(tmp_path, "docs/guide.md", "See [the eval doc](EVAL.md#gate).\n")
    assert scan_file(md, tmp_path) == []


def test_external_and_anchor_links_are_skipped(tmp_path):
    md = _write(
        tmp_path,
        "README.md",
        "[site](https://example.com/x) [anchor](#top) [abs](/etc/hosts) [mail](mailto:a@example.test)\n",
    )
    assert scan_file(md, tmp_path) == []


def test_placeholders_and_line_suffixes_are_normalized(tmp_path):
    _write(tmp_path, "src/packet/cli.py", "x = 1\n")
    md = _write(
        tmp_path,
        "README.md",
        "`src/packet/cli.py:12-19` `src/packet/*.py` `src/packet/{name}.py` `src/packet/...`\n",
    )
    assert scan_file(md, tmp_path) == []


def test_pytest_node_id_suffix_is_stripped(tmp_path):
    _write(tmp_path, "tests/test_cli.py", "def test_x():\n    pass\n")
    md = _write(tmp_path, "README.md", "Run `tests/test_cli.py::test_x`.\n")
    assert scan_file(md, tmp_path) == []


def test_fenced_block_paths_are_checked(tmp_path):
    md = _write(tmp_path, "README.md", "```bash\npython scripts/missing_tool.py\n```\n")
    findings = scan_file(md, tmp_path)
    assert [finding.ref for finding in findings] == ["scripts/missing_tool.py"]
    assert findings[0].line == 2


def test_skill_relative_paths_resolve_via_ancestors(tmp_path):
    _write(tmp_path, ".cursor/skills/demo/docs/notes.md", "note\n")
    # docs/notes.md does not exist at the repo root; the skill's own docs/ dir must satisfy it.
    md = _write(tmp_path, ".cursor/skills/demo/SKILL.md", "Config notes: `docs/notes.md`.\n")
    assert scan_file(md, tmp_path) == []


def test_missing_skill_relative_path_is_reported(tmp_path):
    md = _write(tmp_path, ".cursor/skills/demo/SKILL.md", "Config notes: `docs/absent.md`.\n")
    findings = scan_file(md, tmp_path)
    assert [finding.ref for finding in findings] == ["docs/absent.md"]


def test_default_excludes_cover_plans_and_generated_evals():
    assert DEFAULT_EXCLUDES == ("docs/plans/**", "evals/generated", "evals/generated/**")


def test_gitignored_generated_output_path_is_documented_not_missing(tmp_path):
    md = _write(tmp_path, "README.md", "Default output path `evals/generated` is gitignored policy.\n")
    assert scan_file(md, tmp_path) == []
    md.write_text("Plan files land in `evals/generated/manifest.json`.\n", encoding="utf-8")
    assert scan_file(md, tmp_path) == []


def test_excluded_files_are_not_scanned(tmp_path):
    _write(tmp_path, "docs/plans/old.md", "`src/packet/gone.py`\n")
    _write(tmp_path, "evals/generated/plan.md", "`src/packet/gone.py`\n")
    _write(tmp_path, "docs/keep.md", "fine\n")
    files = iter_markdown_files(tmp_path, DEFAULT_EXCLUDES)
    rels = [path.relative_to(tmp_path).as_posix() for path in files]
    assert rels == ["docs/keep.md"]
    assert check_repo(tmp_path, DEFAULT_EXCLUDES) == []


def test_extra_exclude_flag_applies(tmp_path):
    _write(tmp_path, "docs/skip/old.md", "`src/packet/gone.py`\n")
    assert main(["--root", str(tmp_path), "--exclude", "docs/skip/**"]) == 0
    assert main(["--root", str(tmp_path)]) == 1


def test_scope_is_readme_design_docs_and_cursor_skills(tmp_path):
    _write(tmp_path, "README.md", "r\n")
    _write(tmp_path, "DESIGN.md", "d\n")
    _write(tmp_path, "docs/a.md", "a\n")
    _write(tmp_path, ".cursor/skills/s/SKILL.md", "s\n")
    _write(tmp_path, "bench/README.md", "`src/packet/gone.py`\n")
    _write(tmp_path, "evals/README.md", "`src/packet/gone.py`\n")
    files = iter_markdown_files(tmp_path, DEFAULT_EXCLUDES)
    rels = [path.relative_to(tmp_path).as_posix() for path in files]
    assert rels == [".cursor/skills/s/SKILL.md", "DESIGN.md", "README.md", "docs/a.md"]


def test_json_output_lists_findings(tmp_path, capsys):
    _write(tmp_path, "README.md", "`src/packet/missing.py`\n")
    assert main(["--root", str(tmp_path), "--format", "json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload == [{"file": "README.md", "line": 1, "ref": "src/packet/missing.py"}]


def test_text_output_format(tmp_path, capsys):
    _write(tmp_path, "README.md", "`src/packet/missing.py`\n")
    assert main(["--root", str(tmp_path)]) == 1
    assert "README.md:1: missing path 'src/packet/missing.py'" in capsys.readouterr().out


def test_bad_root_exits_2(tmp_path, capsys):
    assert main(["--root", str(tmp_path / "absent")]) == 2
    assert "not a directory" in capsys.readouterr().err


def test_bad_flag_exits_2(tmp_path):
    assert main(["--root", str(tmp_path), "--format", "yaml"]) == 2


def test_help_exits_0():
    assert main(["--help"]) == 0


def test_repo_docs_have_no_drift():
    assert check_repo(REPO, DEFAULT_EXCLUDES) == []
    assert main(["--root", str(REPO)]) == 0
