#!/usr/bin/env python3
"""GMA-763: fail CI when repo docs or skill templates reference missing paths.

Stdlib-only and repo-local: no network, no live profile directories. Scans
markdown links, inline code spans, and fenced code blocks in the doc corpus
and verifies each repo-relative reference exists under --root or under an
ancestor directory of the referencing markdown file up to --root (skill
docs may write paths relative to the skill directory).

Exit codes: 0 pass, 1 missing path(s) found, 2 usage/CLI error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

# Historical planning records and generated eval plans are out of scope.
DEFAULT_EXCLUDES: tuple[str, ...] = ("docs/plans/**", "evals/generated", "evals/generated/**")

# Gitignored generated output is a documented path even when it is absent from
# a fresh checkout; the exclude globs above cover the same paths inside docs.
_GENERATED_PATHS: frozenset[str] = frozenset({"evals/generated"})

_SCOPED_FILES: tuple[str, ...] = ("README.md", "DESIGN.md")
_SCOPED_DIRS: tuple[str, ...] = ("docs", ".cursor/skills")

_TOP_LEVEL_PREFIXES: tuple[str, ...] = (
    "src/",
    "scripts/",
    "tests/",
    "docs/",
    "bench/",
    "evals/",
    ".github/",
    ".cursor/",
)

# Glob/template placeholders and regex/glob character classes.
_PLACEHOLDER_CHARS: frozenset[str] = frozenset("*?<>{}$[]")

_LINK_RE = re.compile(r"\[[^\]\n]*\]\(([^()\s]+)\)")
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_EXTERNAL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")

# A repo path token: optional ./ then a known top-level prefix, starting at a
# token boundary. Lookbehind rejects host paths (~/, /, tmg-wiki/), URLs
# (scheme://), and :line prefixes glued to the token. $VAR/ prefixes are
# caught by the placeholder-character skip after normalization.
_PATH_TOKEN_RE = re.compile(
    r"(?<![\w/.:~=-])"
    r"(?<!://)"
    r"(?<!tmg-wiki/)"
    r"(?:\./)?(?:" + "|".join(re.escape(p) for p in _TOP_LEVEL_PREFIXES) + r")"
    r"[^\s`'\"<>]*"
)
_NODE_ID_RE = re.compile(r"::.*$")
_LINE_SUFFIX_RE = re.compile(r":\d+(?:-\d+)?$")


class _UsageError(Exception):
    """CLI/usage error mapped to exit code 2."""


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    ref: str


def _has_placeholder(token: str) -> bool:
    if any(ch in _PLACEHOLDER_CHARS for ch in token):
        return True
    return "..." in token


def _normalize_token(raw: str) -> str | None:
    """Strip ./, trailing punctuation, pytest node IDs, and :line suffixes."""
    token = raw
    if token.startswith("./"):
        token = token[2:]
    token = token.rstrip(".,:;)'\"")
    token = _NODE_ID_RE.sub("", token)
    token = _LINE_SUFFIX_RE.sub("", token)
    token = token.rstrip(".,:;)'\"")
    if not token or _has_placeholder(token):
        return None
    return token


def _path_tokens(segment: str) -> list[str]:
    """Normalized repo-path tokens from one inline span or fenced-block line."""
    tokens: list[str] = []
    for match in _PATH_TOKEN_RE.finditer(segment):
        normalized = _normalize_token(match.group(0))
        if normalized is not None:
            tokens.append(normalized)
    return tokens


def _link_missing_ref(target: str, md_file: Path, root: Path) -> str | None:
    """The broken link target to report, or None when the link is fine.

    Skips external schemes, anchors, angle-bracket placeholders, and host
    absolute paths. Resolves relative to the markdown file's parent; the
    resolved path must stay inside root and exist.
    """
    target = target.strip()
    # Prefix checks are invariant under the #fragment/?query split below;
    # "/" also covers protocol-relative "//host" targets.
    if not target or target.startswith(("<", "#", "/")) or _EXTERNAL_SCHEME_RE.match(target):
        return None
    target = target.split("#", 1)[0].split("?", 1)[0]
    if not target or _has_placeholder(target):
        return None
    resolved = (md_file.parent / target).resolve()
    if resolved.is_relative_to(root) and resolved.exists():
        return None
    # Escaping links (../../outside) are reported as written in the doc.
    return target


def iter_markdown_files(root: Path, excludes: Sequence[str]) -> list[Path]:
    """In-scope markdown files, sorted, with exclude globs applied."""
    candidates: list[Path] = []
    for name in _SCOPED_FILES:
        path = root / name
        if path.is_file():
            candidates.append(path)
    for directory in _SCOPED_DIRS:
        base = root / directory
        if base.is_dir():
            candidates.extend(sorted(base.rglob("*.md")))
    kept: list[Path] = []
    for path in sorted(set(candidates)):
        rel = path.relative_to(root).as_posix()
        if any(_glob_match(rel, pattern) for pattern in excludes):
            continue
        kept.append(path)
    return kept


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            parts.append(".*")
            i += 2
        elif ch == "*":
            parts.append("[^/]*")
            i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(ch))
            i += 1
    return re.compile("".join(parts) + r"\Z")


def _glob_match(rel: str, pattern: str) -> bool:
    """Glob match where ** spans directories (PurePath.match does not)."""
    return _glob_to_regex(pattern).match(rel) is not None


def _token_exists(token: str, md_file: Path, root: Path) -> bool:
    """True when the token exists under root or a doc-directory ancestor.

    Skill docs write paths relative to the skill directory (e.g. `bin/doctor.sh`
    in .cursor/skills/<skill>/features/README.md), so also try the markdown
    file's directory and each ancestor up to --root, inclusive. Documented
    gitignored output paths (evals/generated) count as existing.
    """
    if token in _GENERATED_PATHS or token.startswith("evals/generated/"):
        return True
    base = md_file.parent
    while True:
        if (base / token).exists():
            return True
        if base == root or base == base.parent:
            return False
        base = base.parent


def _missing_tokens(segment: str, md_file: Path, root: Path) -> list[str]:
    """Repo-path tokens from one span or fenced line that exist nowhere in scope."""
    return [token for token in _path_tokens(segment) if not _token_exists(token, md_file, root)]


def _scan_non_fenced_line(line: str, md_file: Path, root: Path) -> list[str]:
    """Missing refs from markdown links plus inline code spans on one line."""
    missing: list[str] = []
    for match in _LINK_RE.finditer(line):
        ref = _link_missing_ref(match.group(1), md_file, root)
        if ref is not None:
            missing.append(ref)
    without_links = _LINK_RE.sub(" ", line)
    for match in _INLINE_CODE_RE.finditer(without_links):
        missing.extend(_missing_tokens(match.group(2), md_file, root))
    return missing


def _fence_open(fence: re.Match[str] | None) -> tuple[str, int] | None:
    """(char, length) when the line opens a fence, else None.

    Backtick fence info strings may not contain backticks, so such a line
    stays ordinary markdown.
    """
    if fence is None:
        return None
    marker, info = fence.group(1), fence.group(2)
    if marker[0] == "`" and "`" in info:
        return None
    return marker[0], len(marker)


def _fence_close(fence: re.Match[str] | None, fence_char: str, fence_len: int) -> bool:
    """True when the line closes the open fence: same char, long enough, no info."""
    return (
        fence is not None
        and fence.group(1)[0] == fence_char
        and len(fence.group(1)) >= fence_len
        and not fence.group(2).strip()
    )


def scan_file(md_file: Path, root: Path) -> list[Finding]:
    """Missing-path findings for one markdown file, in line order."""
    findings: list[Finding] = []
    rel = md_file.relative_to(root).as_posix()
    lines = md_file.read_text(encoding="utf-8").splitlines()
    fence_char: str | None = None
    fence_len = 0
    for lineno, line in enumerate(lines, start=1):
        fence = _FENCE_OPEN_RE.match(line)
        if fence_char is None:
            opened = _fence_open(fence)
            if opened is not None:
                fence_char, fence_len = opened
                continue
            refs = _scan_non_fenced_line(line, md_file, root)
        elif _fence_close(fence, fence_char, fence_len):
            fence_char = None
            fence_len = 0
            continue
        else:
            refs = _missing_tokens(line, md_file, root)
        for ref in refs:
            findings.append(Finding(file=rel, line=lineno, ref=ref))
    return findings


def check_repo(root: Path, excludes: Sequence[str]) -> list[Finding]:
    findings: list[Finding] = []
    for md_file in iter_markdown_files(root, excludes):
        findings.extend(scan_file(md_file, root))
    return findings


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _UsageError(message)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _ArgumentParser(
        prog="check_doc_code_drift.py",
        description="Fail when docs or skill templates reference missing repo paths.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="repository root (default: parent of this script's directory)",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="GLOB",
        help=(
            "repo-relative glob to skip (repeatable); defaults "
            "docs/plans/**, evals/generated, and evals/generated/** always apply"
        ),
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
        help="output format (default: text)",
    )
    try:
        args = parser.parse_args(argv)
    except _UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        # --help exits 0; any other argparse exit is a CLI error (2).
        return 0 if exc.code == 0 else 2
    root: Path = args.root.resolve()
    if not root.is_dir():
        print(f"error: --root is not a directory: {args.root}", file=sys.stderr)
        return 2
    excludes = [*DEFAULT_EXCLUDES, *args.exclude]
    findings = check_repo(root, excludes)
    if args.output_format == "json":
        payload = [{"file": f.file, "line": f.line, "ref": f.ref} for f in findings]
        print(json.dumps(payload, indent=2))
    else:
        for finding in findings:
            print(f"{finding.file}:{finding.line}: missing path '{finding.ref}'")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
