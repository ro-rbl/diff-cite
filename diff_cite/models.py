from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DiffLine:
    kind: str  # "add" | "del" | "ctx"
    old_line: int | None
    new_line: int | None
    text: str  # line content without leading +, -, or space


@dataclass(frozen=True)
class DiffHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header: str
    lines: tuple[DiffLine, ...]


@dataclass(frozen=True)
class FileDiff:
    old_path: str
    new_path: str
    status: str  # "added" | "deleted" | "modified" | "renamed"
    hunks: tuple[DiffHunk, ...]

    @property
    def path(self) -> str:
        return self.new_path if self.new_path and self.new_path != "/dev/null" else self.old_path

    @property
    def added_count(self) -> int:
        return sum(1 for h in self.hunks for ln in h.lines if ln.kind == "add")

    @property
    def deleted_count(self) -> int:
        return sum(1 for h in self.hunks for ln in h.lines if ln.kind == "del")


@dataclass(frozen=True)
class ReviewFinding:
    finding_id: int
    source: str  # "static" | "llm"
    severity: str  # "HIGH" | "MEDIUM" | "LOW"
    category: str  # e.g. SECRET_LEAK, SILENT_EXCEPT, BUG, EDGE_CASE, SECURITY, PERF
    file: str
    line: int
    quote: str
    issue: str
    fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FindingCheck:
    finding: ReviewFinding
    verified: bool
    status: str  # VERIFIED | WRONG_LINE | PARAPHRASED | SHORT_QUOTE | MISSING_FILE | NOT_FOUND
    detail: str
    matched_line: int | None = None
    best_similarity: float = 0.0
    nearest_line: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.finding.to_dict(),
            "verified": self.verified,
            "status": self.status,
            "detail": self.detail,
            "matched_line": self.matched_line,
            "best_similarity": round(self.best_similarity, 4),
            "nearest_line": self.nearest_line,
        }


@dataclass(frozen=True)
class VerificationResult:
    summary: str
    checks: tuple[FindingCheck, ...]
    total_findings: int
    verified_findings: int
    dropped_findings: int
    precision: float
    score: float
    passed: bool
    feedback: str
    parse_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "total_findings": self.total_findings,
            "verified_findings": self.verified_findings,
            "dropped_findings": self.dropped_findings,
            "precision": round(self.precision, 4),
            "score": round(self.score, 4),
            "passed": self.passed,
            "parse_error": self.parse_error,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True)
class ChatResponse:
    content: str
    thinking: str
    done_reason: str
    prompt_eval_count: int
    eval_count: int
    wall_seconds: float
    error: str | None = None


@dataclass(frozen=True)
class AttemptRecord:
    attempt: int
    mode: str  # "draft" | "repair" | "critic_repair" | "restart"
    model: str
    critic_model: str | None
    temperature: float
    wall_seconds: float
    eval_count: int
    draft_hash: str
    duplicate: bool
    critic_used: bool
    critic_error: str | None
    critic_notes: str
    raw_content: str
    verification: VerificationResult
    is_new_best: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "mode": self.mode,
            "model": self.model,
            "critic_model": self.critic_model,
            "temperature": self.temperature,
            "wall_seconds": round(self.wall_seconds, 3),
            "eval_count": self.eval_count,
            "draft_hash": self.draft_hash,
            "duplicate": self.duplicate,
            "critic_used": self.critic_used,
            "critic_error": self.critic_error,
            "critic_notes": self.critic_notes,
            "raw_content": self.raw_content,
            "is_new_best": self.is_new_best,
            "verification": self.verification.to_dict(),
        }


@dataclass(frozen=True)
class ReviewConfig:
    model: str = "gemma4:12b"
    critic_model: str | None = "qwen3:8b"
    max_attempts: int = 4
    temperature: float = 0.2
    repeat_penalty: float = 1.03
    num_ctx: int = 8192
    num_predict: int = 2048
    request_timeout: float = 300.0
    critic_timeout: float = 300.0
    cooldown_seconds: float = 1.5
    think: bool | None = False
    seed: int = 42
    max_diff_chars: int = 22000
    use_caffeinate: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
