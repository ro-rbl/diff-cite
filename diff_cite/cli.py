"""Command-line interface for diff-cite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .diff_parser import load_git_diff, parse_unified_diff
from .engine import run_llm_review
from .models import ChatResponse, FileDiff, ReviewConfig, ReviewFinding
from .ollama_client import OllamaClient
from .report import (
    compute_grade,
    render_review_html,
    render_review_markdown,
    render_review_svg,
    render_terminal_receipt,
    write_all_reports,
)
from .static_checks import run_static_checks
from .verifier import verify_review

_SEV_ORDER = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}


def _should_fail(findings: list[ReviewFinding], fail_on: str) -> bool:
    level = (fail_on or "NONE").strip().upper()
    if level == "NONE":
        return False
    threshold = _SEV_ORDER.get(level, 99)
    return any(_SEV_ORDER.get(f.severity.strip().upper(), 0) >= threshold for f in findings)


def _resolve_diff_files(
    *,
    repo: str,
    staged: bool,
    base: str | None,
    diff_file: str | None,
) -> list[FileDiff]:
    if diff_file:
        path = Path(diff_file)
        if not path.is_file():
            raise FileNotFoundError(f"Diff file not found: {path}")
        _, files = load_git_diff(diff_file=path)
        return files
    _, files = load_git_diff(repo_dir=Path(repo), staged=staged, base=base)
    return files


class _DemoMockClient:
    """Deterministic offline ChatClient demonstrating hallucination detection -> self-repair."""

    def __init__(self) -> None:
        self._calls = 0

    def list_models(self) -> list[str]:
        return ["demo-local:mock"]

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        seed: int | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        think: bool | None = None,
        repeat_penalty: float | None = None,
        keep_alive: str | int | None = None,
        timeout_seconds: float | None = None,
    ) -> ChatResponse:
        self._calls += 1
        if self._calls == 1:
            # Round 1: 1 valid finding + 1 WRONG_LINE (line 20 instead of 22) + 1 HALLUCINATED line 99
            payload = {
                "summary": (
                    "Found a missing authorization check on session revocation, an off-by-one loop "
                    "skipping the first batch item, and a suspected SQL query issue."
                ),
                "findings": [
                    {
                        "severity": "HIGH",
                        "category": "SECURITY",
                        "file": "auth_service.py",
                        "line": 35,
                        "quote": "revoked = store.delete_all_sessions(target_user_id)",
                        "issue": (
                            "Missing authorization check: revoke_user_sessions never verifies that "
                            "requester_id matches target_user_id or holds admin privileges before "
                            "revoking another user's sessions."
                        ),
                        "fix": (
                            "Verify `requester_id == target_user_id or store.is_admin(requester_id)` "
                            "and raise PermissionError before deleting sessions."
                        ),
                    },
                    {
                        "severity": "HIGH",
                        "category": "BUG",
                        "file": "worker.py",
                        "line": 14,  # WRONG_LINE: actual line is 22
                        "quote": "for idx in range(1, min(len(jobs), max_items)):",
                        "issue": (
                            "Off-by-one loop starts at index 1 instead of 0, silently skipping "
                            "jobs[0] on every batch."
                        ),
                        "fix": "Change `range(1, min(len(jobs), max_items))` to `range(min(len(jobs), max_items))`.",
                    },
                    {
                        "severity": "HIGH",
                        "category": "SECURITY",
                        "file": "auth_service.py",
                        "line": 99,  # HALLUCINATED: does not exist anywhere in diff
                        "quote": 'cursor.execute(f"SELECT * FROM users WHERE id = {user_id}")',
                        "issue": "Unsanitized SQL interpolation allows SQL injection.",
                        "fix": "Use parameterized SQL queries.",
                    },
                ],
            }
            return ChatResponse(
                content=json.dumps(payload, indent=2),
                thinking="",
                done_reason="stop",
                prompt_eval_count=620,
                eval_count=215,
                wall_seconds=1.8,
                error=None,
            )

        # Round 2 (repair): fixes WRONG_LINE (20 -> 22), drops hallucinated line 99, adds valid off-by-one retry check
        payload = {
            "summary": (
                "Verified two high-impact logic/security defects beyond static checks: missing "
                "authorization on session revocation and an off-by-one loop skipping jobs[0]."
            ),
            "findings": [
                {
                    "severity": "HIGH",
                    "category": "SECURITY",
                    "file": "auth_service.py",
                    "line": 35,
                    "quote": "revoked = store.delete_all_sessions(target_user_id)",
                    "issue": (
                        "Missing authorization check: revoke_user_sessions never verifies that "
                        "requester_id matches target_user_id or holds admin privileges before "
                        "revoking another user's sessions."
                    ),
                    "fix": (
                        "Verify `requester_id == target_user_id or store.is_admin(requester_id)` "
                        "and raise PermissionError before deleting sessions."
                    ),
                },
                {
                    "severity": "HIGH",
                    "category": "BUG",
                    "file": "worker.py",
                    "line": 22,
                    "quote": "for idx in range(1, min(len(jobs), max_items)):",
                    "issue": (
                        "Off-by-one loop starts at index 1 instead of 0, silently skipping "
                        "jobs[0] on every batch."
                    ),
                    "fix": "Change `range(1, min(len(jobs), max_items))` to `range(min(len(jobs), max_items))`.",
                },
                {
                    "severity": "MEDIUM",
                    "category": "BUG",
                    "file": "auth_service.py",
                    "line": 30,
                    "quote": "return failed_attempts <= MAX_LOGIN_ATTEMPTS",
                    "issue": (
                        "Off-by-one retry bound permits MAX_LOGIN_ATTEMPTS + 1 login attempts "
                        "when failed_attempts equals MAX_LOGIN_ATTEMPTS."
                    ),
                    "fix": "Use strict `<` comparison: `return failed_attempts < MAX_LOGIN_ATTEMPTS`.",
                },
            ],
        }
        return ChatResponse(
            content=json.dumps(payload, indent=2),
            thinking="",
            done_reason="stop",
            prompt_eval_count=840,
            eval_count=230,
            wall_seconds=1.4,
            error=None,
        )


def _cmd_demo(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    sample_diff = repo_root / "examples" / "sample_pr.diff"
    if not sample_diff.is_file():
        print(f"Error: sample diff not found at {sample_diff}", file=sys.stderr)
        return 1

    _, files = load_git_diff(diff_file=sample_diff)
    static_findings = run_static_checks(files)
    out_dir = Path(args.out)

    config = ReviewConfig(
        model="demo-local:mock",
        critic_model="demo-critic:mock",
        max_attempts=3,
        temperature=0.2,
        cooldown_seconds=0.0,
        use_caffeinate=False,
    )
    attempts, best = run_llm_review(
        client=_DemoMockClient(),
        files=files,
        static_findings=static_findings,
        out_dir=out_dir,
        config=config,
    )
    artifacts = write_all_reports(
        files=files,
        static_findings=static_findings,
        attempts=attempts,
        best=best,
        out_dir=out_dir,
        mode="demo",
    )
    print(artifacts["terminal_receipt"])
    print(
        f"\nSaved demo reports to {out_dir}:\n"
        f"  - {artifacts['markdown_path']}\n"
        f"  - {artifacts['html_path']}\n"
        f"  - {artifacts['svg_path']}\n"
        f"  - {out_dir / 'attempts.jsonl'}"
    )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    try:
        files = _resolve_diff_files(
            repo=args.repo,
            staged=args.staged,
            base=args.base,
            diff_file=args.diff,
        )
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"Error loading diff: {exc}", file=sys.stderr)
        return 1

    static_findings = run_static_checks(files)
    grade = compute_grade(static_findings, [])

    svg_text: str | None = None
    if args.svg or args.html:
        svg_text = render_review_svg(files, static_findings, [], None)
    if args.svg:
        svg_path = Path(args.svg)
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(svg_text or "", encoding="utf-8")
    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_doc = render_review_html(
            files,
            static_findings,
            [],
            None,
            svg_chart=svg_text or "",
            mode="check",
        )
        html_path.write_text(html_doc, encoding="utf-8")

    failed_gate = _should_fail(static_findings, args.fail_on)

    if args.json:
        payload = {
            "mode": "check",
            "grade": grade,
            "files": [
                {
                    "path": f.path,
                    "status": f.status,
                    "added": f.added_count,
                    "deleted": f.deleted_count,
                }
                for f in files
            ],
            "static_findings": [f.to_dict() for f in static_findings],
            "fail_on": args.fail_on,
            "gate_failed": failed_gate,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif args.markdown:
        print(render_review_markdown(files, static_findings, [], None, mode="check"))
    else:
        print(render_terminal_receipt(files, static_findings, [], None, mode="check"))

    return 2 if failed_gate else 0


def _cmd_verify(args: argparse.Namespace) -> int:
    diff_path = Path(args.diff)
    draft_path = Path(args.draft)
    if not diff_path.is_file():
        print(f"Error: diff file not found: {diff_path}", file=sys.stderr)
        return 1
    if not draft_path.is_file():
        print(f"Error: draft file not found: {draft_path}", file=sys.stderr)
        return 1

    raw_diff = diff_path.read_text(encoding="utf-8", errors="replace")
    files = parse_unified_diff(raw_diff)
    raw_draft = draft_path.read_text(encoding="utf-8", errors="replace")
    v_res = verify_review(raw_draft, files)

    if args.json:
        print(json.dumps(v_res.to_dict(), indent=2, ensure_ascii=False))
    else:
        badge = "PASS" if v_res.passed else "FAIL"
        print(
            f"VERIFICATION: {badge}  |  verified={v_res.verified_findings}/{v_res.total_findings}  "
            f"dropped={v_res.dropped_findings}  precision={v_res.precision * 100:.1f}%  score={v_res.score:.3f}"
        )
        if v_res.parse_error:
            print(f"PARSE ERROR: {v_res.parse_error}")
        for chk in v_res.checks:
            f = chk.finding
            loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
            mark = "OK" if chk.verified else chk.status
            print(f"  [{mark}] #{f.finding_id} {loc} \"{f.quote}\" -> {chk.detail}")
        if not v_res.passed and v_res.feedback:
            print("\nFeedback:\n" + v_res.feedback)

    return 0 if v_res.passed else 2


def _cmd_review(args: argparse.Namespace) -> int:
    try:
        files = _resolve_diff_files(
            repo=args.repo,
            staged=args.staged,
            base=args.base,
            diff_file=args.diff,
        )
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"Error loading diff: {exc}", file=sys.stderr)
        return 1

    if not files:
        print("No diff changes detected; nothing to review.")
        return 0

    static_findings = run_static_checks(files)
    critic_model = args.critic_model
    if critic_model and critic_model.strip().lower() in {"none", "off", "null"}:
        critic_model = None

    config = ReviewConfig(
        model=args.model,
        critic_model=critic_model,
        max_attempts=args.max_attempts,
        temperature=args.temperature,
        repeat_penalty=args.repeat_penalty,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        request_timeout=args.timeout,
        critic_timeout=args.critic_timeout,
        cooldown_seconds=args.cooldown,
        think=args.think,
        use_caffeinate=not args.no_caffeinate,
    )

    out_dir = Path(args.out)
    client = OllamaClient(host=args.host)
    attempts, best = run_llm_review(
        client=client,
        files=files,
        static_findings=static_findings,
        out_dir=out_dir,
        config=config,
    )
    artifacts = write_all_reports(
        files=files,
        static_findings=static_findings,
        attempts=attempts,
        best=best,
        out_dir=out_dir,
        mode="review",
    )
    print(artifacts["terminal_receipt"])
    print(
        f"\nSaved review reports to {out_dir}:\n"
        f"  - {artifacts['markdown_path']}\n"
        f"  - {artifacts['html_path']}\n"
        f"  - {artifacts['svg_path']}\n"
        f"  - {out_dir / 'attempts.jsonl'}"
    )

    verified_llm = [c.finding for c in best.verification.checks if c.verified]
    combined = [*static_findings, *verified_llm]
    return 2 if _should_fail(combined, args.fail_on) else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diff-cite",
        description=(
            "100% local, zero-dependency git diff / PR reviewer with deterministic "
            "hunk-line citation verification."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # demo
    p_demo = sub.add_parser(
        "demo",
        help="Run a deterministic 2-round offline demo on examples/sample_pr.diff.",
    )
    p_demo.add_argument(
        "--out",
        default="examples/demo_out",
        help="Output directory for demo reports (default: examples/demo_out).",
    )
    p_demo.set_defaults(func=_cmd_demo)

    # check
    p_check = sub.add_parser(
        "check",
        help="Instant deterministic static risk audit on live git diff or a .diff file (no Ollama needed).",
    )
    p_check.add_argument("--repo", default=".", help="Git repository directory (default: .).")
    p_check.add_argument("--staged", action="store_true", help="Inspect staged changes (`git diff --cached`).")
    p_check.add_argument("--base", default=None, help="Compare against a base git ref (e.g. main).")
    p_check.add_argument("--diff", default=None, help="Path to a unified .diff file instead of invoking git.")
    p_check.add_argument(
        "--static-only",
        action="store_true",
        default=True,
        help="Run deterministic static checks only (always true for `check`).",
    )
    p_check.add_argument(
        "--fail-on",
        choices=("HIGH", "MEDIUM", "LOW", "NONE"),
        default="NONE",
        help="Return exit code 2 if any finding meets or exceeds this severity (default: NONE).",
    )
    p_check.add_argument("--json", action="store_true", help="Output structured JSON to stdout.")
    p_check.add_argument("--markdown", action="store_true", help="Output GitHub-Flavored Markdown to stdout.")
    p_check.add_argument("--svg", default=None, help="Write dark-mode SVG chart to PATH.")
    p_check.add_argument("--html", default=None, help="Write standalone dark-mode HTML report to PATH.")
    p_check.set_defaults(func=_cmd_check)

    # verify
    p_verify = sub.add_parser(
        "verify",
        help="Deterministically verify an LLM JSON review file against a unified diff (100%% offline).",
    )
    p_verify.add_argument("--diff", required=True, help="Path to unified .diff file.")
    p_verify.add_argument("--draft", required=True, help="Path to LLM JSON review file.")
    p_verify.add_argument("--json", action="store_true", help="Output verification result as JSON.")
    p_verify.set_defaults(func=_cmd_verify)

    # review
    p_rev = sub.add_parser(
        "review",
        help="Run full local Ollama best-draft + skeptical critic + deterministic hunk verifier review.",
    )
    p_rev.add_argument("--repo", default=".", help="Git repository directory (default: .).")
    p_rev.add_argument("--staged", action="store_true", help="Review staged changes (`git diff --cached`).")
    p_rev.add_argument("--base", default=None, help="Compare against a base git ref (e.g. main).")
    p_rev.add_argument("--diff", default=None, help="Path to a unified .diff file instead of invoking git.")
    p_rev.add_argument("--out", default="runs/latest", help="Output directory for reports and logs.")
    p_rev.add_argument("--model", default="gemma4:12b", help="Local Ollama reviewer model (default: gemma4:12b).")
    p_rev.add_argument(
        "--critic-model",
        default="qwen3:8b",
        help="Local Ollama skeptical critic model for Round 3+ (default: qwen3:8b; use 'none' to reuse --model).",
    )
    p_rev.add_argument("--max-attempts", type=int, default=4, help="Max verification loop rounds (default: 4).")
    p_rev.add_argument("--temperature", type=float, default=0.2, help="Base sampling temperature (default: 0.2).")
    p_rev.add_argument("--repeat-penalty", type=float, default=1.03, help="Ollama repeat_penalty (default: 1.03).")
    p_rev.add_argument("--num-ctx", type=int, default=8192, help="Ollama context window (default: 8192).")
    p_rev.add_argument("--num-predict", type=int, default=2048, help="Max output tokens (default: 2048).")
    p_rev.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable or disable model thinking mode (default: --no-think).",
    )
    p_rev.add_argument("--timeout", type=float, default=300.0, help="Reviewer request timeout in seconds (default: 300).")
    p_rev.add_argument(
        "--critic-timeout",
        type=float,
        default=300.0,
        help="Critic request timeout in seconds (default: 300).",
    )
    p_rev.add_argument("--cooldown", type=float, default=1.5, help="Cooldown seconds between attempts (default: 1.5).")
    p_rev.add_argument(
        "--fail-on",
        choices=("HIGH", "MEDIUM", "LOW", "NONE"),
        default="NONE",
        help="Return exit code 2 if any verified finding meets or exceeds this severity (default: NONE).",
    )
    p_rev.add_argument("--no-caffeinate", action="store_true", help="Disable macOS caffeinate while running.")
    p_rev.add_argument("--host", default=None, help="Ollama host URL (default: OLLAMA_HOST or http://127.0.0.1:11434).")
    p_rev.set_defaults(func=_cmd_review)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
