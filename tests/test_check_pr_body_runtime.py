"""GMA-760: PR bodies must report local test and build runtimes with a main baseline."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.check_pr_body_runtime import check_body, main, repo_rules, runtime_values, section_text

REPO = Path(__file__).resolve().parents[1]
BUDGET = REPO / "docs" / "policy" / "runtime-budget.json"
POLICY = {
    "version": 1,
    "default": {"regression_pct": 25, "test_budget_s": None, "build_budget_s": None},
    "repos": {"packet": {"test_budget_s": None, "build_budget_s": None}},
}


def _body(
    test_value: str = "12.4s (baseline 11.6s on main 46d23a0)",
    build_value: str = "8.1s (baseline 7.9s on main 46d23a0)",
) -> str:
    return (
        "## Summary\n\ndid a thing\n\n"
        "## Verification evidence\n\n"
        f"- Local test runtime: {test_value}\n"
        f"- Local build runtime: {build_value}\n"
    )


def _main(tmp_path: Path, monkeypatch, body: str, policy: dict | None = None) -> int:
    budget = tmp_path / "runtime-budget.json"
    budget.write_text(json.dumps(POLICY if policy is None else policy), encoding="utf-8")
    monkeypatch.setenv("PR_BODY", body)
    return main(["--budget-file", str(budget), "--repo", "packet"])


def test_valid_body_passes():
    assert check_body(_body(), policy=POLICY, repo="packet") == []


def test_missing_section_reports_both_lines():
    findings = check_body("## Summary\n\ndid a thing\n", policy=POLICY, repo="packet")
    assert len(findings) == 2
    assert all("Missing" in finding and "Verification evidence" in finding for finding in findings)


def test_missing_one_line_is_reported():
    body = "## Verification evidence\n\n- Local test runtime: 12.4s (baseline 11.6s on main 46d23a0)\n"
    findings = check_body(body, policy=POLICY, repo="packet")
    assert len(findings) == 1
    assert "Local build runtime" in findings[0]


def test_duplicate_line_is_reported():
    body = _body() + "- Local test runtime: 12.4s (baseline 11.6s on main 46d23a0)\n"
    findings = check_body(body, policy=POLICY, repo="packet")
    assert any("Duplicate" in finding for finding in findings)


def test_regression_over_limit_fails():
    findings = check_body(_body(test_value="15s (baseline 10s on main 46d23a0)"), policy=POLICY, repo="packet")
    assert any("regression" in finding and "50%" in finding for finding in findings)


def test_regression_at_limit_passes():
    assert check_body(_body(test_value="12.5s (baseline 10s on main 46d23a0)"), policy=POLICY, repo="packet") == []


def test_zero_baseline_fails():
    findings = check_body(_body(test_value="1s (baseline 0s on main 46d23a0)"), policy=POLICY, repo="packet")
    assert any("baseline must be greater than 0" in finding for finding in findings)


def test_malformed_value_fails():
    findings = check_body(_body(test_value="fast"), policy=POLICY, repo="packet")
    assert any("must be seconds with a baseline" in finding for finding in findings)


def test_docs_only_na_passes_for_both_kinds():
    assert check_body(_body("N/A (docs-only)", "N/A (docs-only)"), policy=POLICY, repo="packet") == []


def test_no_build_step_na_passes_for_build_only():
    body = _body(build_value="N/A (no build step)")
    assert check_body(body, policy=POLICY, repo="packet") == []
    findings = check_body(_body(test_value="N/A (no build step)"), policy=POLICY, repo="packet")
    assert any("Local test runtime must be seconds" in finding for finding in findings)


def test_budget_overrun_fails():
    policy = {**POLICY, "repos": {"packet": {"test_budget_s": 10}}}
    findings = check_body(_body(), policy=policy, repo="packet")
    assert any("over the packet budget 10s" in finding for finding in findings)


def test_repo_null_budget_overrides_default():
    policy = {
        "default": {"regression_pct": 25, "test_budget_s": 1, "build_budget_s": None},
        "repos": {"packet": {"test_budget_s": None}},
    }
    rules = repo_rules(policy, "packet")
    assert rules["test_budget_s"] is None
    assert check_body(_body(), policy=policy, repo="packet") == []


def test_lines_inside_html_comment_do_not_count():
    body = (
        "## Verification evidence\n\n"
        "<!--\n- Local test runtime: 12.4s (baseline 11.6s on main 46d23a0)\n-->\n"
    )
    findings = check_body(body, policy=POLICY, repo="packet")
    assert len(findings) == 2


def test_lines_inside_fence_do_not_count():
    body = (
        "## Verification evidence\n\n```\n"
        "Local test runtime: 12.4s (baseline 11.6s on main 46d23a0)\n"
        "Local build runtime: 8.1s (baseline 7.9s on main 46d23a0)\n```\n"
    )
    assert len(check_body(body, policy=POLICY, repo="packet")) == 2


def test_indented_code_lines_do_not_count():
    body = (
        "## Verification evidence\n\n"
        "    Local test runtime: 12.4s (baseline 11.6s on main 46d23a0)\n"
    )
    findings = check_body(body, policy=POLICY, repo="packet")
    assert any("Local test runtime" in finding for finding in findings)


def test_lines_after_section_end_do_not_count():
    body = _body() + "\n## Notes\n\n- Local test runtime: bogus\n"
    assert check_body(body, policy=POLICY, repo="packet") == []


def test_backticked_values_are_accepted():
    body = _body("`12.4s (baseline 11.6s on main 46d23a0)`", "`8.1s (baseline 7.9s on main 46d23a0)`")
    assert check_body(body, policy=POLICY, repo="packet") == []


def test_heading_match_is_case_insensitive():
    body = _body().replace("## Verification evidence", "## VERIFICATION EVIDENCE")
    assert check_body(body, policy=POLICY, repo="packet") == []


def test_section_text_absent_returns_none():
    assert section_text("## Summary\n\nnothing\n") is None


def test_main_valid_body_exits_0(tmp_path, monkeypatch):
    assert _main(tmp_path, monkeypatch, _body()) == 0


def test_main_missing_lines_exit_1(tmp_path, monkeypatch, capsys):
    assert _main(tmp_path, monkeypatch, "## Summary\n\nnothing\n") == 1
    assert "::error title=PR body runtime::" in capsys.readouterr().out


def test_main_missing_budget_file_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PR_BODY", _body())
    code = main(["--budget-file", str(tmp_path / "absent.json"), "--repo", "packet"])
    assert code == 2
    assert "Cannot read budget file" in capsys.readouterr().out


def test_main_non_object_policy_exits_2(tmp_path, monkeypatch):
    budget = tmp_path / "runtime-budget.json"
    budget.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("PR_BODY", _body())
    assert main(["--budget-file", str(budget), "--repo", "packet"]) == 2


def test_main_exempt_repo_exits_0(tmp_path, monkeypatch):
    policy = {**POLICY, "exempt_repos": ["packet"]}
    assert _main(tmp_path, monkeypatch, "", policy=policy) == 0


def test_repo_budget_file_matches_policy_shape():
    data = json.loads(BUDGET.read_text(encoding="utf-8"))
    assert data == POLICY


def test_pr_template_has_verification_evidence_placeholders():
    template = (REPO / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
    section = section_text(template)
    assert section is not None
    values = runtime_values(section)
    assert len(values["test"]) == 1
    assert len(values["build"]) == 1
