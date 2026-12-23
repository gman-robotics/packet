"""GMA-764: docs/deviations files follow the naming rule, required fields, and zero-PII guard."""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEVIATIONS = REPO / "docs" / "deviations"

_NAME_RE = re.compile(r"^[0-9]{3}-[a-z0-9]+(-[a-z0-9]+)*\.md$")
_REQUIRED_HEADINGS = ("## Intentional behavior", "## Why", "## Do not revert", "## Revisit when")
_OWNERS = {"tom", "morgan"}
_STATUSES = {"active", "retired"}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_ALLOWED_EMAIL_DOMAINS = {"example.test", "example.com"}
# Phone-like digit runs, excluding ISO dates (YYYY-MM-DD): the first group is at
# most 3 digits, so a 4-digit year never starts a match.
_PHONE_RE = re.compile(r"\+?\d{1,3}(?:[\d ().-]*\d){8,}")
_URL_CRED_RE = re.compile(r"://[^/\s:@]+:[^/\s@]+@")
_ADDRESS_RE = re.compile(
    r"\b\d+\s+[A-Za-z]+\s+(Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd)\b",
    re.IGNORECASE,
)
_COORD_RE = re.compile(r"-?\d{1,3}\.\d{4,}\s*,\s*-?\d{1,3}\.\d{4,}")
_SECRET_RE = re.compile(r"\b(sk-[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|AKIA[A-Z0-9]{8,}|xox[bap]-[A-Za-z0-9-]{8,})")


def _deviation_files() -> list[Path]:
    return sorted(path for path in DEVIATIONS.iterdir() if _NAME_RE.match(path.name))


def _field(text: str, name: str) -> str | None:
    match = re.search(rf"^{name}:\s*(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else None


def test_directory_has_deviation_files():
    assert DEVIATIONS.is_dir()
    assert _deviation_files(), "expected at least the seeded DEV-001 and DEV-002 files"


def test_file_names_match_the_naming_rule():
    for path in DEVIATIONS.iterdir():
        if path.name == "README.md":
            continue
        assert _NAME_RE.match(path.name), f"bad deviation file name: {path.name}"


def test_number_prefixes_are_unique():
    prefixes = [path.name[:3] for path in _deviation_files()]
    assert len(prefixes) == len(set(prefixes))


def test_each_file_is_under_50_lines():
    for path in _deviation_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) < 50, f"{path.name} has {len(lines)} lines (limit: under 50)"


def test_title_matches_filename_prefix():
    for path in _deviation_files():
        first = path.read_text(encoding="utf-8").splitlines()[0]
        assert first.startswith(f"# DEV-{path.name[:3]}: "), f"{path.name}: bad title {first!r}"


def test_required_fields_are_present_and_valid():
    for path in _deviation_files():
        text = path.read_text(encoding="utf-8")
        assert _field(text, "Status") in _STATUSES, f"{path.name}: Status must be active or retired"
        assert _field(text, "Owner") in _OWNERS, f"{path.name}: Owner must be tom or morgan"
        date = _field(text, "Date")
        assert date is not None and _DATE_RE.match(date), f"{path.name}: Date must be YYYY-MM-DD"
        scope = _field(text, "Scope")
        assert scope, f"{path.name}: Scope must list repo-relative paths"


def test_scope_paths_exist():
    for path in _deviation_files():
        scope = _field(path.read_text(encoding="utf-8"), "Scope") or ""
        for rel in (part.strip() for part in scope.split(",")):
            assert rel, f"{path.name}: empty Scope entry"
            assert (REPO / rel).exists(), f"{path.name}: Scope path does not exist: {rel}"


def test_required_headings_are_present():
    for path in _deviation_files():
        text = path.read_text(encoding="utf-8")
        for heading in _REQUIRED_HEADINGS:
            assert heading in text.splitlines(), f"{path.name}: missing heading {heading}"


def test_zero_pii_and_secrets():
    for path in sorted(DEVIATIONS.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for match in _EMAIL_RE.finditer(text):
            assert match.group(1).lower() in _ALLOWED_EMAIL_DOMAINS, f"{path.name}: real email address"
        assert not _PHONE_RE.search(text), f"{path.name}: phone-number-like digit run"
        assert not _URL_CRED_RE.search(text), f"{path.name}: credentials in a URL"
        assert not _ADDRESS_RE.search(text), f"{path.name}: street address"
        assert not _COORD_RE.search(text), f"{path.name}: coordinate pair"
        assert not _SECRET_RE.search(text), f"{path.name}: secret-like token"


def test_readme_keeps_no_shared_index():
    readme = (DEVIATIONS / "README.md").read_text(encoding="utf-8")
    for path in _deviation_files():
        assert path.name not in readme, f"README.md must stay schema-only; it lists {path.name}"
