"""Unified diff parser, git diff loader, and numbered diff formatter."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from diff_cite.models import DiffHunk, DiffLine, FileDiff

_DIFF_GIT_RE = re.compile(
    r'^diff --git (?:"a/(?P<old_q>(?:\\.|[^"\\])*)"|a/(?P<old_u>\S+)) '
    r'(?:"b/(?P<new_q>(?:\\.|[^"\\])*)"|b/(?P<new_u>\S+))\s*$'
)
_HUNK_HEADER_RE = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$"
)
_FILE_META_PREFIXES = (
    "diff --git ",
    "index ",
    "old mode ",
    "new mode ",
    "deleted file mode ",
    "new file mode ",
    "copy from ",
    "copy to ",
    "rename from ",
    "rename to ",
    "similarity index ",
    "dissimilarity index ",
    "Binary files ",
    "GIT binary patch",
)


def _unescape_git_path(path: str) -> str:
    """Decode common C-style escapes used in quoted git diff paths."""
    if "\\" not in path:
        return path
    return (
        path.replace('\\"', '"')
        .replace("\\\\", "\\")
        .replace("\\t", "\t")
        .replace("\\n", "\n")
    )


def _parse_header_path(raw_value: str, prefix: str) -> str:
    """Parse path from a `--- ` or `+++ ` unified diff header line."""
    # Strip optional timestamp separated by tab in non-git unified diffs.
    token = raw_value.split("\t", 1)[0].strip()
    if token.startswith('"') and token.endswith('"') and len(token) >= 2:
        token = _unescape_git_path(token[1:-1])
    if token == "/dev/null":
        return "/dev/null"
    if token.startswith(prefix):
        return token[len(prefix) :]
    return token


def _parse_diff_git_line(line: str) -> tuple[str, str]:
    """Extract (old_path, new_path) from a `diff --git` header line."""
    match = _DIFF_GIT_RE.match(line)
    if match:
        old_path = (
            _unescape_git_path(match.group("old_q"))
            if match.group("old_q") is not None
            else match.group("old_u")
        )
        new_path = (
            _unescape_git_path(match.group("new_q"))
            if match.group("new_q") is not None
            else match.group("new_u")
        )
        return old_path, new_path

    # Fallback for unusual paths containing spaces without quotes.
    rest = line[len("diff --git ") :].strip()
    marker = " b/"
    idx = rest.rfind(marker)
    if idx != -1 and rest.startswith("a/"):
        return rest[2:idx], rest[idx + len(marker) :]
    parts = rest.split()
    if len(parts) >= 2:
        old_p = parts[0][2:] if parts[0].startswith("a/") else parts[0]
        new_p = parts[1][2:] if parts[1].startswith("b/") else parts[1]
        return old_p, new_p
    return "", ""


def _resolve_status(
    explicit_status: str | None,
    old_path: str,
    new_path: str,
) -> str:
    if explicit_status is not None:
        return explicit_status
    if old_path == "/dev/null":
        return "added"
    if new_path == "/dev/null":
        return "deleted"
    if old_path and new_path and old_path != new_path:
        return "renamed"
    return "modified"


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse a standard unified diff into structured FileDiff objects."""
    if not diff_text or not diff_text.strip():
        return []

    normalized = diff_text.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = normalized.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()

    files: list[FileDiff] = []

    # Current file state
    in_file = False
    old_path = ""
    new_path = ""
    explicit_status: str | None = None
    is_binary = False
    hunks: list[DiffHunk] = []

    # Current hunk state
    in_hunk = False
    hunk_old_start = 0
    hunk_old_count = 0
    hunk_new_start = 0
    hunk_new_count = 0
    hunk_header = ""
    hunk_lines: list[DiffLine] = []
    old_ln = 0
    new_ln = 0
    old_rem = 0
    new_rem = 0

    def flush_hunk() -> None:
        nonlocal in_hunk, hunk_lines
        if in_hunk:
            hunks.append(
                DiffHunk(
                    old_start=hunk_old_start,
                    old_count=hunk_old_count,
                    new_start=hunk_new_start,
                    new_count=hunk_new_count,
                    header=hunk_header,
                    lines=tuple(hunk_lines),
                )
            )
            in_hunk = False
            hunk_lines = []

    def flush_file() -> None:
        nonlocal in_file, old_path, new_path, explicit_status, is_binary, hunks
        flush_hunk()
        if in_file and (old_path or new_path):
            status = _resolve_status(explicit_status, old_path, new_path)
            final_old = "/dev/null" if status == "added" else old_path
            final_new = "/dev/null" if status == "deleted" else new_path
            files.append(
                FileDiff(
                    old_path=final_old,
                    new_path=final_new,
                    status=status,
                    hunks=() if is_binary else tuple(hunks),
                )
            )
        in_file = False
        old_path = ""
        new_path = ""
        explicit_status = None
        is_binary = False
        hunks = []

    i = 0
    total = len(raw_lines)
    while i < total:
        line = raw_lines[i]

        # 1. Start of a new git file section
        if line.startswith("diff --git "):
            flush_file()
            in_file = True
            old_path, new_path = _parse_diff_git_line(line)
            i += 1
            continue

        # 2. Active hunk body (respect remaining line counts so deleted `-- ` lines
        #    are not confused with `--- ` file headers)
        if in_hunk:
            if line.startswith("\\"):
                # e.g. "\ No newline at end of file"
                i += 1
                continue

            hunk_match = _HUNK_HEADER_RE.match(line)
            if hunk_match:
                flush_hunk()
                in_hunk = True
                hunk_old_start = int(hunk_match.group(1))
                hunk_old_count = (
                    int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
                )
                hunk_new_start = int(hunk_match.group(3))
                hunk_new_count = (
                    int(hunk_match.group(4)) if hunk_match.group(4) is not None else 1
                )
                hunk_header = hunk_match.group(5).strip()
                old_ln = hunk_old_start
                new_ln = hunk_new_start
                old_rem = hunk_old_count
                new_rem = hunk_new_count
                i += 1
                continue

            expecting_hunk_line = old_rem > 0 or new_rem > 0

            if not expecting_hunk_line and (
                line.startswith(_FILE_META_PREFIXES)
                or line.startswith("--- ")
                or line.startswith("+++ ")
            ):
                flush_hunk()
                # Re-process this line outside hunk state.
                continue

            if line.startswith("+"):
                hunk_lines.append(
                    DiffLine(kind="add", old_line=None, new_line=new_ln, text=line[1:])
                )
                new_ln += 1
                if new_rem > 0:
                    new_rem -= 1
                i += 1
                continue

            if line.startswith("-"):
                hunk_lines.append(
                    DiffLine(kind="del", old_line=old_ln, new_line=None, text=line[1:])
                )
                old_ln += 1
                if old_rem > 0:
                    old_rem -= 1
                i += 1
                continue

            if line.startswith(" "):
                hunk_lines.append(
                    DiffLine(
                        kind="ctx", old_line=old_ln, new_line=new_ln, text=line[1:]
                    )
                )
                old_ln += 1
                new_ln += 1
                if old_rem > 0:
                    old_rem -= 1
                if new_rem > 0:
                    new_rem -= 1
                i += 1
                continue

            if line == "" and old_rem > 0 and new_rem > 0:
                # Some editors strip trailing space on blank context lines.
                hunk_lines.append(
                    DiffLine(kind="ctx", old_line=old_ln, new_line=new_ln, text="")
                )
                old_ln += 1
                new_ln += 1
                old_rem -= 1
                new_rem -= 1
                i += 1
                continue

            # Line does not belong to hunk; close hunk and re-process.
            flush_hunk()
            continue

        # 3. File metadata and headers (outside hunk)
        if line.startswith("new file mode "):
            explicit_status = "added"
            i += 1
            continue

        if line.startswith("deleted file mode "):
            explicit_status = "deleted"
            i += 1
            continue

        if line.startswith("rename from "):
            explicit_status = "renamed"
            old_path = _parse_header_path(line[len("rename from ") :], "")
            i += 1
            continue

        if line.startswith("rename to "):
            explicit_status = "renamed"
            new_path = _parse_header_path(line[len("rename to ") :], "")
            i += 1
            continue

        if line.startswith("Binary files ") or line.startswith("GIT binary patch"):
            is_binary = True
            if " /dev/null and " in line:
                explicit_status = "added"
            elif " and /dev/null " in line:
                explicit_status = "deleted"
            i += 1
            continue

        if line.startswith("--- "):
            # Plain unified diff without `diff --git` starts a new file here if we
            # already parsed hunks for a previous file.
            if not in_file or hunks:
                flush_file()
                in_file = True
            old_path = _parse_header_path(line[4:], "a/")
            if old_path == "/dev/null" and explicit_status is None:
                explicit_status = "added"
            i += 1
            continue

        if line.startswith("+++ "):
            if not in_file:
                in_file = True
            new_path = _parse_header_path(line[4:], "b/")
            if new_path == "/dev/null" and explicit_status is None:
                explicit_status = "deleted"
            i += 1
            continue

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match:
            if not in_file:
                in_file = True
            in_hunk = True
            hunk_old_start = int(hunk_match.group(1))
            hunk_old_count = (
                int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
            )
            hunk_new_start = int(hunk_match.group(3))
            hunk_new_count = (
                int(hunk_match.group(4)) if hunk_match.group(4) is not None else 1
            )
            hunk_header = hunk_match.group(5).strip()
            old_ln = hunk_old_start
            new_ln = hunk_new_start
            old_rem = hunk_old_count
            new_rem = hunk_new_count
            i += 1
            continue

        i += 1

    flush_file()
    return files


def load_git_diff(
    repo_dir: Path | None = None,
    *,
    staged: bool = False,
    base: str | None = None,
    diff_file: Path | None = None,
) -> tuple[str, list[FileDiff]]:
    """Load a unified diff from a file or by invoking `git diff`."""
    if diff_file is not None:
        raw_diff = Path(diff_file).read_text(encoding="utf-8", errors="replace")
        return raw_diff, parse_unified_diff(raw_diff)

    cwd = Path(repo_dir) if repo_dir is not None else Path.cwd()
    base_cmd = ["git", "diff", "--unified=3"]
    if staged:
        base_cmd.append("--cached")

    candidates: list[list[str]] = []
    if base:
        if ".." in base or staged:
            candidates.append([*base_cmd, base])
        else:
            candidates.append([*base_cmd, f"{base}...HEAD"])
            candidates.append([*base_cmd, base])
    else:
        candidates.append(base_cmd)

    last_error = ""
    for cmd in candidates:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout, parse_unified_diff(proc.stdout)
        last_error = (
            f"git diff failed (exit {proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )

    raise RuntimeError(last_error or "git diff failed")


def format_numbered_diff(
    files: list[FileDiff],
    *,
    max_chars: int = 22000,
) -> str:
    """Format parsed FileDiff objects with explicit line numbers for LLM review."""
    if not files:
        return ""

    out_lines: list[str] = []
    for file_idx, file_diff in enumerate(files):
        if file_idx > 0:
            out_lines.append("")
        out_lines.append(
            f"=== FILE: {file_diff.path} "
            f"(+{file_diff.added_count}/-{file_diff.deleted_count}) ==="
        )
        if not file_diff.hunks:
            out_lines.append(f"(no text hunks; status={file_diff.status})")
            continue

        for hunk in file_diff.hunks:
            hdr = f" {hunk.header}" if hunk.header else ""
            out_lines.append(
                f"@@ -{hunk.old_start},{hunk.old_count} "
                f"+{hunk.new_start},{hunk.new_count} @@{hdr}"
            )
            for ln in hunk.lines:
                if ln.kind == "add":
                    out_lines.append(f"[L{ln.new_line} +] {ln.text}")
                elif ln.kind == "del":
                    out_lines.append(f"[L{ln.old_line} -] {ln.text}")
                else:
                    line_num = ln.new_line if ln.new_line is not None else ln.old_line
                    out_lines.append(f"[L{line_num}  ] {ln.text}")

    full_text = "\n".join(out_lines)
    if max_chars <= 0 or len(full_text) <= max_chars:
        return full_text

    note_template = (
        "\n... [TRUNCATED: diff exceeded {limit} chars; {omitted} chars omitted]"
    )
    # Estimate space needed for the truncation note and trim cleanly at a line break.
    sample_note = note_template.format(limit=max_chars, omitted=len(full_text))
    budget = max_chars - len(sample_note)
    if budget <= 0:
        return full_text[:max_chars]

    cutoff = full_text.rfind("\n", 0, budget)
    if cutoff <= 0:
        cutoff = budget
    prefix = full_text[:cutoff]
    omitted = len(full_text) - len(prefix)
    note = note_template.format(limit=max_chars, omitted=omitted)
    result = prefix + note
    if len(result) > max_chars:
        return result[:max_chars]
    return result
