from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .diff_parser import format_numbered_diff
from .models import AttemptRecord, FileDiff, ReviewConfig, ReviewFinding, VerificationResult
from .ollama_client import ChatClient
from .verifier import verify_review

SYSTEM_REVIEWER = (
    "You are a senior security & reliability code reviewer operating under a strict CITE-OR-DIE rule.\n"
    "Every single finding MUST cite an EXACT file path, EXACT integer line number from the numbered diff, "
    "and an EXACT character-for-character verbatim code quote copied directly from that line.\n"
    "NEVER hallucinate lines, files, symbols, or code that do not exist in the diff.\n"
    "NEVER paraphrase or truncate a quote in the middle. Copy the exact code substring verbatim.\n"
    "Do NOT repeat issues that are already flagged in the DETERMINISTIC STATIC CHECKS section.\n"
    "Focus on genuine bugs, missing authorization checks, off-by-one errors, edge cases, concurrency/reliability "
    "flaws, and security logic flaws. If no additional issues exist beyond the static checks, return an empty list.\n"
    "Return ONLY valid JSON matching this exact schema (no prose outside JSON):\n"
    "{\n"
    '  "summary": "1-3 sentence technical assessment of the PR diff",\n'
    '  "findings": [\n'
    "    {\n"
    '      "severity": "HIGH|MEDIUM|LOW",\n'
    '      "category": "BUG|SECURITY|EDGE_CASE|PERF|RELIABILITY",\n'
    '      "file": "exact/path.py",\n'
    '      "line": 42,\n'
    '      "quote": "exact verbatim code from that line",\n'
    '      "issue": "clear explanation of the bug or risk",\n'
    '      "fix": "concrete minimal code fix"\n'
    "    }\n"
    "  ]\n"
    "}"
)

SYSTEM_CRITIC = (
    "You are a skeptical diff-review auditor checking a candidate JSON code review against the raw numbered diff "
    "and deterministic verifier diagnostics.\n"
    "In <= 8 crisp bullets, tell the reviewer:\n"
    "1. Which VERIFIED findings to KEEP untouched.\n"
    "2. For each REJECTED finding (WRONG_LINE, PARAPHRASED, SHORT_QUOTE, MISSING_FILE, NOT_FOUND), copy the EXACT "
    "file path, integer line number, and verbatim code from the numbered diff that fixes it — or instruct to DELETE "
    "the finding immediately if it is hallucinated or unsupported by the diff.\n"
    "3. Any high-signal logic, security, or edge-case bug in the diff that the draft missed (excluding issues "
    "already flagged by static checks).\n"
    "Do NOT output JSON yourself; give exact, surgical repair instructions."
)


@contextmanager
def _exclusive_out_lock(out_dir: Path) -> Iterator[None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".lock"
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        fh.close()
        raise RuntimeError(f"Output directory {out_dir} is already locked by another diff-cite run.") from exc
    try:
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()}\n")
        fh.flush()
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


@contextmanager
def _macos_caffeinate(enabled: bool) -> Iterator[None]:
    proc: subprocess.Popen[bytes] | None = None
    if enabled and platform.system() == "Darwin":
        try:
            proc = subprocess.Popen(
                ["caffeinate", "-i", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            proc = None
    try:
        yield
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _format_static_context(static_findings: list[ReviewFinding]) -> str:
    if not static_findings:
        return "(none)"
    lines: list[str] = []
    for f in static_findings:
        loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
        lines.append(f"- [{f.severity}] ({f.category}) {loc} :: {f.issue}")
    return "\n".join(lines)


def _build_initial_messages(diff_text: str, static_text: str) -> list[dict[str, str]]:
    user_prompt = (
        "Review the numbered unified diff below for real bugs, security flaws, edge cases, "
        "performance traps, and reliability issues.\n\n"
        "ALREADY FLAGGED BY DETERMINISTIC STATIC CHECKS (do NOT repeat these):\n"
        f"{static_text}\n\n"
        "STRICT CITATION RULES:\n"
        "- Every finding MUST use the exact file path and integer line number shown in the numbered diff.\n"
        "- Every finding's `quote` MUST be copied verbatim character-for-character from that exact line.\n"
        "- Output ONLY valid JSON.\n\n"
        f"NUMBERED DIFF:\n{diff_text}"
    )
    return [
        {"role": "system", "content": SYSTEM_REVIEWER},
        {"role": "user", "content": user_prompt},
    ]


def _build_repair_messages(
    diff_text: str,
    static_text: str,
    best_record: AttemptRecord,
    critic_notes: str,
    fresh_restart: bool,
) -> list[dict[str, str]]:
    if fresh_restart:
        user_prompt = (
            "Previous drafts got stuck repeating the same unverified citations.\n"
            "Start cleanly from the NUMBERED DIFF below and report only real bugs (not already in static checks) "
            "where EVERY `file`, integer `line`, and `quote` matches the numbered diff character-for-character.\n\n"
            "ALREADY FLAGGED BY DETERMINISTIC STATIC CHECKS (do NOT repeat these):\n"
            f"{static_text}\n\n"
            "VERIFIER DIAGNOSTICS FROM BEST DRAFT:\n"
            f"{best_record.verification.feedback}\n\n"
            "Output ONLY valid JSON.\n\n"
            f"NUMBERED DIFF:\n{diff_text}"
        )
    else:
        critic_section = f"\nSKEPTICAL CRITIC AUDIT:\n{critic_notes}\n" if critic_notes else ""
        user_prompt = (
            f"BEST DRAFT SO FAR (score={best_record.verification.score:.3f}, "
            f"verified={best_record.verification.verified_findings}/{best_record.verification.total_findings}, "
            f"dropped={best_record.verification.dropped_findings}):\n"
            f"{best_record.raw_content}\n\n"
            "DETERMINISTIC VERIFIER FEEDBACK:\n"
            f"{best_record.verification.feedback}\n"
            f"{critic_section}\n"
            "ALREADY FLAGGED BY DETERMINISTIC STATIC CHECKS (do NOT repeat these):\n"
            f"{static_text}\n\n"
            "TASK:\n"
            "- KEEP all already-VERIFIED findings intact.\n"
            "- FIX every REJECTED finding by using the exact file path, integer line number, and verbatim quote "
            "from NUMBERED DIFF — or DELETE any hallucinated/unsupported finding.\n"
            "- Achieve 0 rejected findings (100% citation precision).\n"
            "- Output ONLY valid JSON.\n\n"
            f"NUMBERED DIFF:\n{diff_text}"
        )
    return [
        {"role": "system", "content": SYSTEM_REVIEWER},
        {"role": "user", "content": user_prompt},
    ]


def _build_critic_messages(diff_text: str, static_text: str, best_record: AttemptRecord) -> list[dict[str, str]]:
    user_prompt = (
        "CURRENT BEST DRAFT:\n"
        f"{best_record.raw_content}\n\n"
        "DETERMINISTIC VERIFIER FEEDBACK:\n"
        f"{best_record.verification.feedback}\n\n"
        "ALREADY FLAGGED BY DETERMINISTIC STATIC CHECKS (do not ask reviewer to repeat these):\n"
        f"{static_text}\n\n"
        f"RAW NUMBERED DIFF:\n{diff_text}"
    )
    return [
        {"role": "system", "content": SYSTEM_CRITIC},
        {"role": "user", "content": user_prompt},
    ]


def _is_better(candidate: VerificationResult, incumbent: VerificationResult) -> bool:
    if candidate.passed != incumbent.passed:
        return candidate.passed
    return (
        candidate.score,
        candidate.verified_findings,
        -candidate.dropped_findings,
    ) > (
        incumbent.score,
        incumbent.verified_findings,
        -incumbent.dropped_findings,
    )


def run_llm_review(
    *,
    client: ChatClient,
    files: list[FileDiff],
    static_findings: list[ReviewFinding],
    out_dir: Path,
    config: ReviewConfig,
) -> tuple[list[AttemptRecord], AttemptRecord]:
    """Run the Exp-7 winning best-draft + skeptical critic + deterministic hunk-verifier loop."""
    if not files:
        raise ValueError("No diff files provided for review.")

    diff_text = format_numbered_diff(files, max_chars=config.max_diff_chars)
    static_text = _format_static_context(static_findings)

    attempts: list[AttemptRecord] = []
    best: AttemptRecord | None = None
    seen_hashes: set[str] = set()
    dup_streak = 0

    with _exclusive_out_lock(out_dir), _macos_caffeinate(config.use_caffeinate):
        meta_path = out_dir / "meta.json"
        attempts_path = out_dir / "attempts.jsonl"
        if attempts_path.exists():
            attempts_path.unlink()

        meta_path.write_text(
            json.dumps(
                {
                    "files": [
                        {
                            "path": f.path,
                            "status": f.status,
                            "added": f.added_count,
                            "deleted": f.deleted_count,
                        }
                        for f in files
                    ],
                    "static_findings_count": len(static_findings),
                    "config": config.to_dict(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        for attempt in range(1, max(1, config.max_attempts) + 1):
            critic_used = False
            critic_error: str | None = None
            critic_notes = ""
            fresh_restart = False

            if attempt == 1 or best is None:
                mode = "draft"
                temp = config.temperature
                messages = _build_initial_messages(diff_text, static_text)
            else:
                # Exp 7 winning rule: NEVER blindly discard best draft; only restart on dup_streak >= 2
                if dup_streak >= 2:
                    mode = "restart"
                    fresh_restart = True
                    temp = min(0.65, config.temperature + 0.30)
                    dup_streak = 0
                elif attempt >= 3:
                    mode = "critic_repair"
                    temp = min(0.55, config.temperature + 0.15)
                    critic_model = config.critic_model or config.model
                    critic_used = True
                    c_resp = client.chat(
                        critic_model,
                        _build_critic_messages(diff_text, static_text, best),
                        temperature=0.15,
                        seed=config.seed + attempt * 100,
                        num_ctx=config.num_ctx,
                        num_predict=768,
                        think=config.think,
                        repeat_penalty=config.repeat_penalty,
                        timeout_seconds=config.critic_timeout,
                    )
                    if c_resp.error or not c_resp.content.strip():
                        critic_error = c_resp.error or "Empty critic response"
                    else:
                        critic_notes = c_resp.content.strip()
                else:
                    mode = "repair"
                    temp = min(0.45, config.temperature + 0.10)

                messages = _build_repair_messages(
                    diff_text=diff_text,
                    static_text=static_text,
                    best_record=best,
                    critic_notes=critic_notes,
                    fresh_restart=fresh_restart,
                )

            resp = client.chat(
                config.model,
                messages,
                temperature=temp,
                seed=config.seed + attempt,
                num_ctx=config.num_ctx,
                num_predict=config.num_predict,
                think=config.think,
                repeat_penalty=config.repeat_penalty,
                timeout_seconds=config.request_timeout,
            )

            raw_content = resp.content if not resp.error else ""
            draft_hash = _hash_text(raw_content)
            is_dup = draft_hash in seen_hashes and bool(raw_content.strip())
            seen_hashes.add(draft_hash)
            dup_streak = dup_streak + 1 if is_dup else 0

            if resp.error:
                v_res = VerificationResult(
                    summary="",
                    checks=(),
                    total_findings=0,
                    verified_findings=0,
                    dropped_findings=0,
                    precision=0.0,
                    score=0.0,
                    passed=False,
                    feedback=f"MODEL ERROR: {resp.error}",
                    parse_error=resp.error,
                )
            else:
                v_res = verify_review(raw_content, files)

            is_new_best = best is None or _is_better(v_res, best.verification)

            record = AttemptRecord(
                attempt=attempt,
                mode=mode,
                model=config.model,
                critic_model=(config.critic_model or config.model) if critic_used else None,
                temperature=temp,
                wall_seconds=resp.wall_seconds,
                eval_count=resp.eval_count,
                draft_hash=draft_hash,
                duplicate=is_dup,
                critic_used=critic_used,
                critic_error=critic_error,
                critic_notes=critic_notes,
                raw_content=raw_content,
                verification=v_res,
                is_new_best=is_new_best,
            )
            attempts.append(record)
            _append_jsonl(attempts_path, record.to_dict())
            if is_new_best:
                best = record

            if v_res.passed:
                break
            if attempt < config.max_attempts and config.cooldown_seconds > 0:
                time.sleep(config.cooldown_seconds)

    assert best is not None
    return attempts, best
