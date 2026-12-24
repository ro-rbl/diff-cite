"""Deterministic citation verifier and LLM review JSON parser."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from diff_cite.models import DiffLine, FileDiff, FindingCheck, ReviewFinding, VerificationResult

MIN_QUOTE_CHARS = 8
_PARAPHRASE_THRESHOLD = 0.45

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_LINE_NUM_RE = re.compile(r"-?\d+")

_QUOTE_TRANSLATION = str.maketrans(
    {
        '"': "'",
        "\u2018": "'",  # left single quotation mark
        "\u2019": "'",  # right single quotation mark
        "\u201a": "'",  # single low-9 quotation mark
        "\u201b": "'",  # single high-reversed-9 quotation mark
        "\u201c": "'",  # left double quotation mark
        "\u201d": "'",  # right double quotation mark
        "\u201e": "'",  # double low-9 quotation mark
        "\u201f": "'",  # double high-reversed-9 quotation mark
        "\u2032": "'",  # prime
        "\u2033": "'",  # double prime
    }
)

_SEVERITY_MAP = {
    "HIGH": "HIGH",
    "CRITICAL": "HIGH",
    "ERROR": "HIGH",
    "SEVERE": "HIGH",
    "MEDIUM": "MEDIUM",
    "MODERATE": "MEDIUM",
    "WARN": "MEDIUM",
    "WARNING": "MEDIUM",
    "LOW": "LOW",
    "MINOR": "LOW",
    "INFO": "LOW",
    "NIT": "LOW",
}


def normalize_code(text: str) -> str:
    """Normalize quotes and whitespace for deterministic substring matching."""
    translated = text.translate(_QUOTE_TRANSLATION)
    return _WHITESPACE_RE.sub(" ", translated).strip()


def _normalize_file_path(path: str) -> str:
    cleaned = path.strip().strip("`\"'")
    cleaned = cleaned.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _parse_line_number(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        match = _LINE_NUM_RE.search(value)
        if match:
            return int(match.group(0))
    return 0


def _extract_json_candidates(raw: str) -> list[str]:
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    candidates: list[str] = []

    for match in _FENCED_BLOCK_RE.finditer(cleaned):
        block = match.group(1).strip()
        if block:
            candidates.append(block)

    # Also add outermost `{ ... }` span.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        outer = cleaned[start : end + 1].strip()
        if outer not in candidates:
            candidates.append(outer)

    if cleaned and cleaned not in candidates:
        candidates.append(cleaned)

    return candidates


def parse_llm_review(raw: str) -> tuple[str, list[ReviewFinding], str | None]:
    """Parse an LLM JSON review response into (summary, findings, parse_error)."""
    if not raw or not raw.strip():
        return "", [], "Empty LLM response; expected JSON object."

    candidates = _extract_json_candidates(raw)
    if not candidates:
        return "", [], "No JSON object found in LLM response."

    data: Any = None
    last_error = "Could not parse JSON object from response."
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = f"Invalid JSON: {exc}"
            continue
        if isinstance(parsed, dict):
            data = parsed
            if "findings" in parsed or "summary" in parsed:
                break
        else:
            last_error = f"Expected JSON object at root, got {type(parsed).__name__}."

    if not isinstance(data, dict):
        return "", [], last_error

    if "findings" not in data:
        return "", [], "JSON object missing required 'findings' array."

    raw_findings = data.get("findings")
    if not isinstance(raw_findings, list):
        return (
            "",
            [],
            f"Expected 'findings' to be a list, got {type(raw_findings).__name__}.",
        )

    summary = str(data.get("summary") or "").strip()
    findings: list[ReviewFinding] = []

    for idx, item in enumerate(raw_findings, start=1):
        if not isinstance(item, dict):
            return (
                "",
                [],
                f"Finding #{idx} must be a JSON object, got {type(item).__name__}.",
            )

        raw_sev = str(item.get("severity") or "MEDIUM").strip().upper()
        severity = _SEVERITY_MAP.get(raw_sev, "MEDIUM")
        category = str(item.get("category") or "GENERAL").strip().upper() or "GENERAL"
        file_path = _normalize_file_path(str(item.get("file") or ""))
        line_num = _parse_line_number(item.get("line", 0))
        quote = str(item.get("quote") or "").strip()
        issue = str(item.get("issue") or "").strip()
        fix = str(item.get("fix") or "").strip()

        findings.append(
            ReviewFinding(
                finding_id=idx,
                source="llm",
                severity=severity,
                category=category,
                file=file_path,
                line=line_num,
                quote=quote,
                issue=issue,
                fix=fix,
            )
        )

    return summary, findings, None


def _tokenize_code(text: str) -> set[str]:
    norm = normalize_code(text).lower()
    tokens = set(_TOKEN_RE.findall(norm))
    if tokens:
        return tokens
    return {tok for tok in norm.split(" ") if tok}


def _token_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _line_number(ln: DiffLine) -> int:
    num = ln.new_line or ln.old_line
    return int(num) if num is not None else 0


def _resolve_file_diff(
    finding_file: str,
    file_map: dict[str, FileDiff],
) -> FileDiff | None:
    if finding_file in file_map:
        return file_map[finding_file]

    norm = _normalize_file_path(finding_file)
    if norm in file_map:
        return file_map[norm]

    # Normalized key match
    for key, fdiff in file_map.items():
        if _normalize_file_path(key) == norm:
            return fdiff

    # Unambiguous basename fallback
    if norm:
        target_name = Path(norm).name
        matches = [
            fdiff
            for key, fdiff in file_map.items()
            if Path(_normalize_file_path(key)).name == target_name
        ]
        if len(matches) == 1:
            return matches[0]

    return None


def verify_finding(
    finding: ReviewFinding,
    file_map: dict[str, FileDiff],
) -> FindingCheck:
    """Deterministically verify a single ReviewFinding against parsed diff hunks."""
    norm_quote = normalize_code(finding.quote)
    if len(norm_quote) < MIN_QUOTE_CHARS:
        return FindingCheck(
            finding=finding,
            verified=False,
            status="SHORT_QUOTE",
            detail=(
                f"Quote too short ({len(norm_quote)} < {MIN_QUOTE_CHARS} normalized "
                "chars). Cite a longer verbatim code snippet from the diff."
            ),
            matched_line=None,
            best_similarity=0.0,
            nearest_line="",
        )

    file_diff = _resolve_file_diff(finding.file, file_map)
    if file_diff is None:
        known = ", ".join(sorted(file_map.keys())) or "(none)"
        return FindingCheck(
            finding=finding,
            verified=False,
            status="MISSING_FILE",
            detail=(
                f"File '{finding.file}' is not in the diff. "
                f"Valid files: {known}."
            ),
            matched_line=None,
            best_similarity=0.0,
            nearest_line="",
        )

    # Collect (line_num, raw_text, norm_text) across all hunks for this file
    entries: list[tuple[int, str, str]] = []
    pair_entries: list[tuple[int, str, str]] = []
    for hunk in file_diff.hunks:
        hunk_items: list[tuple[int, str, str]] = []
        for ln in hunk.lines:
            ln_num = _line_number(ln)
            raw_txt = ln.text.strip()
            norm_txt = normalize_code(ln.text)
            item = (ln_num, raw_txt, norm_txt)
            entries.append(item)
            hunk_items.append(item)
        for idx in range(len(hunk_items) - 1):
            ln1, raw1, norm1 = hunk_items[idx]
            _ln2, raw2, norm2 = hunk_items[idx + 1]
            combined_norm = normalize_code(f"{norm1} {norm2}")
            combined_raw = f"{raw1} {raw2}".strip()
            pair_entries.append((ln1, combined_raw, combined_norm))

    # 1. Check exact line match (or +/- 1 line for multiline statements)
    near_matches: list[tuple[int, int, str]] = []
    for ln_num, raw_txt, norm_txt in entries:
        if norm_quote in norm_txt:
            dist = abs(ln_num - finding.line)
            if dist <= 1:
                near_matches.append((dist, ln_num, raw_txt))

    if not near_matches:
        for ln_num, raw_txt, norm_txt in pair_entries:
            if norm_quote in norm_txt:
                dist = abs(ln_num - finding.line)
                if dist <= 1:
                    near_matches.append((dist, ln_num, raw_txt))

    if near_matches:
        near_matches.sort(key=lambda item: (item[0], item[1]))
        _dist, matched_line, matched_raw = near_matches[0]
        return FindingCheck(
            finding=finding,
            verified=True,
            status="VERIFIED",
            detail=f"Verified verbatim quote at {file_diff.path}:L{matched_line}.",
            matched_line=matched_line,
            best_similarity=1.0,
            nearest_line=matched_raw,
        )

    # 2. Check verbatim substring match on ANY other line in this file's diff hunks
    other_matches: list[tuple[int, int, str]] = []
    for ln_num, raw_txt, norm_txt in entries:
        if norm_quote in norm_txt:
            other_matches.append((abs(ln_num - finding.line), ln_num, raw_txt))

    if not other_matches:
        for ln_num, raw_txt, norm_txt in pair_entries:
            if norm_quote in norm_txt:
                other_matches.append((abs(ln_num - finding.line), ln_num, raw_txt))

    if other_matches:
        other_matches.sort(key=lambda item: (item[0], item[1]))
        _dist, matched_line, matched_raw = other_matches[0]
        return FindingCheck(
            finding=finding,
            verified=False,
            status="WRONG_LINE",
            detail=(
                f"Quote appears verbatim at {file_diff.path}:L{matched_line}, "
                f"not L{finding.line}. Change 'line' to {matched_line}."
            ),
            matched_line=matched_line,
            best_similarity=1.0,
            nearest_line=matched_raw,
        )

    # 3. Token-Jaccard similarity against all hunk lines in this file
    quote_tokens = _tokenize_code(finding.quote)
    best_sim = 0.0
    best_line_num: int | None = None
    best_raw = ""
    best_dist = 10**9

    for ln_num, raw_txt, norm_txt in entries:
        sim = _token_jaccard(quote_tokens, _tokenize_code(norm_txt))
        dist = abs(ln_num - finding.line)
        if sim > best_sim or (sim == best_sim and sim > 0.0 and dist < best_dist):
            best_sim = sim
            best_line_num = ln_num
            best_raw = raw_txt
            best_dist = dist

    if best_sim >= _PARAPHRASE_THRESHOLD and best_line_num is not None:
        return FindingCheck(
            finding=finding,
            verified=False,
            status="PARAPHRASED",
            detail=(
                f"Quote is paraphrased (token similarity {best_sim:.2f} with "
                f"{file_diff.path}:L{best_line_num}). Replace 'quote' with a "
                f"verbatim substring from L{best_line_num}."
            ),
            matched_line=best_line_num,
            best_similarity=best_sim,
            nearest_line=best_raw,
        )

    return FindingCheck(
        finding=finding,
        verified=False,
        status="NOT_FOUND",
        detail=(
            f"Quote not found in diff hunks for {file_diff.path} "
            f"(best similarity {best_sim:.2f}). Drop this finding or cite "
            "an exact line present in the diff."
        ),
        matched_line=None,
        best_similarity=best_sim,
        nearest_line=best_raw,
    )


def _build_feedback(checks: tuple[FindingCheck, ...]) -> str:
    failed = [c for c in checks if not c.verified]
    if not failed:
        return f"All {len(checks)}/{len(checks)} findings verified."

    lines = [
        f"Verification failed: {len(failed)} of {len(checks)} finding(s) failed citation checks.",
        "Fix or drop EVERY failing finding below and return the corrected JSON:",
    ]
    for chk in failed:
        f = chk.finding
        header = (
            f"- Finding #{f.finding_id} [{chk.status}] "
            f"{f.file}:L{f.line} ({f.category}): {chk.detail}"
        )
        lines.append(header)
        if chk.nearest_line and chk.status in {"WRONG_LINE", "PARAPHRASED"}:
            lines.append(
                f"  Actual diff line L{chk.matched_line}: `{chk.nearest_line}`"
            )
    return "\n".join(lines)


def verify_review(raw_draft: str, files: list[FileDiff]) -> VerificationResult:
    """Parse and deterministically verify all findings in an LLM review draft."""
    summary, findings, parse_error = parse_llm_review(raw_draft)
    if parse_error is not None:
        feedback = (
            f"PARSE_ERROR: {parse_error}\n"
            "Return ONLY a valid JSON object matching: "
            '{"summary": "...", "findings": [{"severity": "HIGH|MEDIUM|LOW", '
            '"category": "...", "file": "...", "line": 1, "quote": "...", '
            '"issue": "...", "fix": "..."}]}'
        )
        return VerificationResult(
            summary="",
            checks=(),
            total_findings=0,
            verified_findings=0,
            dropped_findings=0,
            precision=0.0,
            score=0.0,
            passed=False,
            feedback=feedback,
            parse_error=parse_error,
        )

    if not findings:
        return VerificationResult(
            summary=summary,
            checks=(),
            total_findings=0,
            verified_findings=0,
            dropped_findings=0,
            precision=1.0,
            score=1.0,
            passed=True,
            feedback="Verified clean review with 0 findings.",
            parse_error=None,
        )

    file_map: dict[str, FileDiff] = {f.path: f for f in files}
    checks = tuple(verify_finding(f, file_map) for f in findings)
    total_findings = len(checks)
    verified_findings = sum(1 for c in checks if c.verified)
    dropped_findings = total_findings - verified_findings
    precision = verified_findings / total_findings
    score = max(0.0, precision - 0.30 * dropped_findings)
    passed = parse_error is None and dropped_findings == 0
    feedback = _build_feedback(checks)

    return VerificationResult(
        summary=summary,
        checks=checks,
        total_findings=total_findings,
        verified_findings=verified_findings,
        dropped_findings=dropped_findings,
        precision=precision,
        score=score,
        passed=passed,
        feedback=feedback,
        parse_error=None,
    )
