"""Deterministic zero-LLM static checks and secret redaction for unified diffs."""

from __future__ import annotations

import re
from pathlib import Path

from diff_cite.models import DiffLine, FileDiff, ReviewFinding

# Known secret token formats
_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("API key token", re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private key block", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")),
)

# Quoted secret/credential assignments (Python, JS/TS, JSON, YAML-ish)
_SECRET_ASSIGN_RE = re.compile(
    r"""(?i)(?P<prefix>(?:["']?[A-Z0-9_]*(?:API_?KEY|SECRET|PASSWORD|PASSWD|TOKEN)[A-Z0-9_]*["']?)\s*[:=]\s*)(?P<quote>["'])(?P<value>[^"']{4,})(?P=quote)"""
)

_PLACEHOLDER_MARKERS = (
    "redacted",
    "example",
    "changeme",
    "change_me",
    "dummy",
    "test_",
    "xxx",
    "placeholder",
    "your_",
    "your-",
    "fake",
    "sample",
    "todo",
    "<",
    ">",
    "${",
    "{{",
)

# Shell / code execution injection patterns
_SUBPROCESS_CALL_SHELL_RE = re.compile(
    r"\b(?:subprocess\.[A-Za-z_]+|Popen|run|call|check_output|check_call)\b.*\bshell\s*=\s*True\b"
)
_SHELL_TRUE_RE = re.compile(r"\bshell\s*=\s*True\b")
_OS_SYSTEM_RE = re.compile(r"\bos\.system\s*\(")
_EVAL_RE = re.compile(r"(?<![.\w])eval\s*\(")
_EXEC_RE = re.compile(r"(?<![.\w])exec\s*\(")

# Silent except patterns
_EXCEPT_HEADER_RE = re.compile(r"^\s*except(?:\s+[^:]+)?:\s*(?:#.*)?$")
_INLINE_SILENT_EXCEPT_RE = re.compile(
    r"^\s*except(?:\s+[^:]+)?:\s*(?:pass|\.\.\.)\s*(?:#.*)?$"
)
_PASS_OR_ELLIPSIS_RE = re.compile(r"^\s*(?:pass|\.\.\.)\s*(?:#.*)?$")

# Hardcoded local user home path pattern (POSIX + Windows)
_HARDCODED_PATH_RE = re.compile(
    r"(?:/(?:Users|home)/[A-Za-z0-9._-]+/|C:\\{1,2}Users\\{1,2})"
)

# Debug leftovers
_DEBUG_RE = re.compile(
    r"""(?:\bbreakpoint\s*\(\s*\)|\bpdb\.set_trace\s*\(\s*\)|\bconsole\.log\s*\(|\bprint\s*\(\s*[fFrR]?["']DEBUG)"""
)

_CODE_EXTENSIONS = frozenset({".py", ".js", ".ts", ".go", ".rs"})
_MISSING_TESTS_MIN_ADDED = 25


def _is_placeholder_secret(value: str) -> bool:
    low = value.strip().lower()
    if not low:
        return True
    if low in {"none", "null", "true", "false", "empty", "unset"}:
        return True
    if any(marker in low for marker in _PLACEHOLDER_MARKERS):
        return True
    if len(set(low)) <= 1:
        return True
    return False


def _is_comment_line(text: str) -> bool:
    stripped = text.lstrip()
    return stripped.startswith(("#", "//", "/*", "* "))


def _is_test_path(path: str) -> bool:
    low = path.lower()
    return "test" in low or "spec" in low


def redact_secret_snippet(line: str) -> str:
    """Mask token patterns and quoted secret assignments with `[REDACTED]`."""
    redacted = line
    for _label, pattern in _TOKEN_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)

    def _mask_assign(match: re.Match[str]) -> str:
        val = match.group("value")
        if val == "[REDACTED]":
            return match.group(0)
        return f"{match.group('prefix')}{match.group('quote')}[REDACTED]{match.group('quote')}"

    redacted = _SECRET_ASSIGN_RE.sub(_mask_assign, redacted)
    return redacted


def _check_secret_leak(text: str) -> str | None:
    """Return a redacted issue description if `text` appears to contain a secret."""
    if "re.compile" in text:
        return None

    for label, pattern in _TOKEN_PATTERNS:
        match = pattern.search(text)
        if match and "[REDACTED]" not in match.group(0):
            return (
                f"Potential hardcoded {label} detected in added line: "
                f"{redact_secret_snippet(text.strip())}"
            )

    assign_match = _SECRET_ASSIGN_RE.search(text)
    if assign_match:
        value = assign_match.group("value")
        if not _is_placeholder_secret(value):
            return (
                "Potential hardcoded credential assignment detected in added line: "
                f"{redact_secret_snippet(text.strip())}"
            )

    return None


def _check_shell_injection(text: str, *, subprocess_in_hunk: bool) -> str | None:
    if _is_comment_line(text) or "re.compile" in text:
        return None
    if _SUBPROCESS_CALL_SHELL_RE.search(text) or (
        subprocess_in_hunk and _SHELL_TRUE_RE.search(text)
    ):
        return (
            "Subprocess invoked with `shell=True`, enabling command injection if "
            "any argument includes untrusted input."
        )
    if _OS_SYSTEM_RE.search(text):
        return (
            "`os.system()` executes commands through a shell, risking command "
            "injection and poor error handling."
        )
    if _EVAL_RE.search(text):
        return (
            "`eval()` executes arbitrary expressions and introduces code injection "
            "risk if passed untrusted data."
        )
    if _EXEC_RE.search(text):
        return (
            "`exec()` executes arbitrary code dynamically and introduces code "
            "injection risk."
        )
    return None


def _first_added_line(file_diff: FileDiff) -> DiffLine | None:
    first_any: DiffLine | None = None
    for hunk in file_diff.hunks:
        for ln in hunk.lines:
            if ln.kind != "add":
                continue
            if first_any is None:
                first_any = ln
            if ln.text.strip():
                return ln
    return first_any


def run_static_checks(files: list[FileDiff]) -> list[ReviewFinding]:
    """Run deterministic zero-LLM static checks over added lines in a diff."""
    findings: list[ReviewFinding] = []
    next_id = 1

    def add_finding(
        *,
        severity: str,
        category: str,
        file: str,
        line: int,
        quote: str,
        issue: str,
        fix: str,
    ) -> None:
        nonlocal next_id
        findings.append(
            ReviewFinding(
                finding_id=next_id,
                source="static",
                severity=severity,
                category=category,
                file=file,
                line=line,
                quote=quote,
                issue=issue,
                fix=fix,
            )
        )
        next_id += 1

    for file_diff in files:
        file_path = file_diff.path
        for hunk in file_diff.hunks:
            lines = hunk.lines
            subprocess_seen = False

            for idx, ln in enumerate(lines):
                if "subprocess" in ln.text or "Popen" in ln.text:
                    subprocess_seen = True

                if ln.kind != "add":
                    continue

                text = ln.text
                stripped = text.strip()
                line_num = ln.new_line or 0

                # 1. SECRET_LEAK (HIGH)
                secret_issue = _check_secret_leak(text)
                if secret_issue is not None:
                    add_finding(
                        severity="HIGH",
                        category="SECRET_LEAK",
                        file=file_path,
                        line=line_num,
                        quote=redact_secret_snippet(stripped),
                        issue=redact_secret_snippet(secret_issue),
                        fix=(
                            "Remove the hardcoded secret, load it from an environment "
                            "variable or secret manager, and rotate any exposed credentials."
                        ),
                    )

                # 2. SHELL_INJECTION (HIGH)
                shell_issue = _check_shell_injection(
                    text, subprocess_in_hunk=subprocess_seen
                )
                if shell_issue is not None:
                    add_finding(
                        severity="HIGH",
                        category="SHELL_INJECTION",
                        file=file_path,
                        line=line_num,
                        quote=redact_secret_snippet(stripped),
                        issue=shell_issue,
                        fix=(
                            "Avoid shell execution and dynamic code evaluation; pass "
                            "an argument list to `subprocess.run(..., shell=False)` or "
                            "use safe parsers like `ast.literal_eval` / `json.loads`."
                        ),
                    )

                # 3. SILENT_EXCEPT (MEDIUM)
                silent_except = False
                if _INLINE_SILENT_EXCEPT_RE.match(text):
                    silent_except = True
                elif _EXCEPT_HEADER_RE.match(text):
                    for nxt in lines[idx + 1 :]:
                        if not nxt.text.strip():
                            continue
                        if nxt.kind == "add" and _PASS_OR_ELLIPSIS_RE.match(nxt.text):
                            silent_except = True
                        break
                if silent_except:
                    add_finding(
                        severity="MEDIUM",
                        category="SILENT_EXCEPT",
                        file=file_path,
                        line=line_num,
                        quote=stripped,
                        issue=(
                            "Exception is caught and silently ignored with `pass`/`...`, "
                            "which hides failures and complicates debugging."
                        ),
                        fix=(
                            "Catch the narrowest expected exception type and log, handle, "
                            "or re-raise it instead of silently swallowing errors."
                        ),
                    )

                # 4. HARDCODED_PATH (MEDIUM)
                if "re.compile" not in text and _HARDCODED_PATH_RE.search(text):
                    add_finding(
                        severity="MEDIUM",
                        category="HARDCODED_PATH",
                        file=file_path,
                        line=line_num,
                        quote=redact_secret_snippet(stripped),
                        issue=(
                            "Hardcoded user home directory path reduces portability "
                            "across machines and CI environments."
                        ),
                        fix=(
                            "Resolve paths dynamically via `Path.home()`, configuration, "
                            "or environment variables instead of hardcoding user paths."
                        ),
                    )

                # 5. DEBUG_LEFTOVER (LOW)
                if (
                    not _is_comment_line(text)
                    and "re.compile" not in text
                    and _DEBUG_RE.search(text)
                ):
                    add_finding(
                        severity="LOW",
                        category="DEBUG_LEFTOVER",
                        file=file_path,
                        line=line_num,
                        quote=redact_secret_snippet(stripped),
                        issue=(
                            "Debug statement or interactive breakpoint left in added code."
                        ),
                        fix=(
                            "Remove the debug statement or replace it with structured "
                            "logging at an appropriate log level."
                        ),
                    )

    # 6. MISSING_TESTS (LOW)
    has_test_file = any(_is_test_path(f.path) for f in files)
    code_files = [
        f
        for f in files
        if Path(f.path).suffix.lower() in _CODE_EXTENSIONS
        and not _is_test_path(f.path)
        and f.added_count > 0
    ]
    total_code_added = sum(f.added_count for f in code_files)
    if not has_test_file and total_code_added >= _MISSING_TESTS_MIN_ADDED and code_files:
        largest = max(code_files, key=lambda f: f.added_count)
        first_ln = _first_added_line(largest)
        if first_ln is not None:
            add_finding(
                severity="LOW",
                category="MISSING_TESTS",
                file=largest.path,
                line=first_ln.new_line or 0,
                quote=redact_secret_snippet(first_ln.text.strip()),
                issue=(
                    f"{total_code_added} lines of production code added across "
                    f"{len(code_files)} file(s) without any accompanying test files "
                    "in this diff."
                ),
                fix=(
                    "Add unit or regression tests covering the new behavior and edge "
                    "cases introduced in these changes."
                ),
            )

    return findings
