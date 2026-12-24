"""Comprehensive stdlib-only unit test suite for diff-cite."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import unittest
import urllib.error
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

from diff_cite.cli import main as cli_main
from diff_cite.diff_parser import format_numbered_diff, load_git_diff, parse_unified_diff
from diff_cite.engine import run_llm_review
from diff_cite.models import (
    AttemptRecord,
    ChatResponse,
    FileDiff,
    ReviewConfig,
    ReviewFinding,
)
from diff_cite.ollama_client import (
    DEFAULT_OLLAMA_HOST,
    OllamaClient,
    resolve_ollama_host,
)
from diff_cite.report import (
    compute_grade,
    render_review_html,
    render_review_markdown,
    render_review_svg,
    render_terminal_receipt,
    write_all_reports,
)
from diff_cite.static_checks import redact_secret_snippet, run_static_checks
from diff_cite.verifier import normalize_code, parse_llm_review, verify_finding, verify_review

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIFF_PATH = REPO_ROOT / "examples" / "sample_pr.diff"
WORK_TESTS_DIR = REPO_ROOT / ".work_tests"


def _make_finding(
    *,
    finding_id: int = 1,
    source: str = "static",
    severity: str = "HIGH",
    category: str = "BUG",
    file: str = "app.py",
    line: int = 10,
    quote: str = "x = compute_value()",
    issue: str = "Sample issue",
    fix: str = "Sample fix",
) -> ReviewFinding:
    return ReviewFinding(
        finding_id=finding_id,
        source=source,
        severity=severity,
        category=category,
        file=file,
        line=line,
        quote=quote,
        issue=issue,
        fix=fix,
    )


class _WorkDirMixin(unittest.TestCase):
    """Provides an isolated scratch directory under REPO_ROOT/.work_tests and cleans it up."""

    work_dir: Path

    @classmethod
    def tearDownClass(cls) -> None:
        if WORK_TESTS_DIR.exists():
            shutil.rmtree(WORK_TESTS_DIR, ignore_errors=True)
        super().tearDownClass()

    def setUp(self) -> None:
        super().setUp()
        self.work_dir = WORK_TESTS_DIR / self.__class__.__name__ / self._testMethodName
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)
        super().tearDown()


class TestDiffParser(_WorkDirMixin):
    """Tests for unified diff parsing, numbered formatting, and live git diff loading."""

    def test_added_deleted_modified_renamed_binary_and_no_newline(self) -> None:
        diff_text = "\n".join(
            [
                "diff --git a/added.py b/added.py",
                "new file mode 100644",
                "index 0000000..1111111",
                "--- /dev/null",
                "+++ b/added.py",
                "@@ -0,0 +1,3 @@",
                "+def greet(name: str) -> str:",
                '+    return f"hello {name}"',
                "+# no newline at eof",
                "\\ No newline at end of file",
                "diff --git a/deleted.py b/deleted.py",
                "deleted file mode 100644",
                "index 2222222..0000000",
                "--- a/deleted.py",
                "+++ /dev/null",
                "@@ -1,2 +0,0 @@",
                "-LEGACY_FLAG = True",
                "-LEGACY_MODE = 'old'",
                "\\ No newline at end of file",
                "diff --git a/mod.py b/mod.py",
                "index 3333333..4444444 100644",
                "--- a/mod.py",
                "+++ b/mod.py",
                "@@ -10,4 +10,5 @@ def compute():",
                " x = 1",
                "-y = 2",
                "+y = 20",
                "+z = 30",
                " return x + y",
                "\\ No newline at end of file",
                "diff --git a/old_name.py b/new_name.py",
                "similarity index 95%",
                "rename from old_name.py",
                "rename to new_name.py",
                "--- a/old_name.py",
                "+++ b/new_name.py",
                "@@ -1 +1 @@",
                "-TITLE = 'old'",
                "+TITLE = 'new'",
                "diff --git a/assets/logo.png b/assets/logo.png",
                "index 5555555..6666666 100644",
                "Binary files a/assets/logo.png and b/assets/logo.png differ",
                "diff --git a/assets/added.png b/assets/added.png",
                "new file mode 100644",
                "Binary files /dev/null and b/assets/added.png differ",
                "diff --git a/assets/removed.png b/assets/removed.png",
                "deleted file mode 100644",
                "Binary files a/assets/removed.png and /dev/null differ",
            ]
        )

        files = parse_unified_diff(diff_text)
        self.assertEqual(len(files), 7)

        # Added file
        f_add = files[0]
        self.assertEqual(f_add.status, "added")
        self.assertEqual(f_add.old_path, "/dev/null")
        self.assertEqual(f_add.new_path, "added.py")
        self.assertEqual(f_add.path, "added.py")
        self.assertEqual(f_add.added_count, 3)
        self.assertEqual(f_add.deleted_count, 0)
        self.assertEqual(
            [(ln.kind, ln.old_line, ln.new_line, ln.text) for ln in f_add.hunks[0].lines],
            [
                ("add", None, 1, "def greet(name: str) -> str:"),
                ("add", None, 2, '    return f"hello {name}"'),
                ("add", None, 3, "# no newline at eof"),
            ],
        )

        # Deleted file
        f_del = files[1]
        self.assertEqual(f_del.status, "deleted")
        self.assertEqual(f_del.old_path, "deleted.py")
        self.assertEqual(f_del.new_path, "/dev/null")
        self.assertEqual(f_del.path, "deleted.py")
        self.assertEqual(f_del.added_count, 0)
        self.assertEqual(f_del.deleted_count, 2)
        self.assertEqual(
            [(ln.kind, ln.old_line, ln.new_line, ln.text) for ln in f_del.hunks[0].lines],
            [
                ("del", 1, None, "LEGACY_FLAG = True"),
                ("del", 2, None, "LEGACY_MODE = 'old'"),
            ],
        )

        # Modified file with exact old_line / new_line tracking
        f_mod = files[2]
        self.assertEqual(f_mod.status, "modified")
        self.assertEqual(f_mod.added_count, 2)
        self.assertEqual(f_mod.deleted_count, 1)
        self.assertEqual(f_mod.hunks[0].header, "def compute():")
        self.assertEqual(
            [(ln.kind, ln.old_line, ln.new_line, ln.text) for ln in f_mod.hunks[0].lines],
            [
                ("ctx", 10, 10, "x = 1"),
                ("del", 11, None, "y = 2"),
                ("add", None, 11, "y = 20"),
                ("add", None, 12, "z = 30"),
                ("ctx", 12, 13, "return x + y"),
            ],
        )

        # Renamed file (with omitted ,1 hunk counts)
        f_ren = files[3]
        self.assertEqual(f_ren.status, "renamed")
        self.assertEqual(f_ren.old_path, "old_name.py")
        self.assertEqual(f_ren.new_path, "new_name.py")
        self.assertEqual(f_ren.path, "new_name.py")
        self.assertEqual(f_ren.hunks[0].old_count, 1)
        self.assertEqual(f_ren.hunks[0].new_count, 1)

        # Binary files
        f_bin_mod, f_bin_add, f_bin_del = files[4], files[5], files[6]
        self.assertEqual((f_bin_mod.status, f_bin_mod.hunks), ("modified", ()))
        self.assertEqual((f_bin_add.status, f_bin_add.path, f_bin_add.hunks), ("added", "assets/added.png", ()))
        self.assertEqual((f_bin_del.status, f_bin_del.path, f_bin_del.hunks), ("deleted", "assets/removed.png", ()))

    def test_format_numbered_diff_and_truncation(self) -> None:
        _, files = load_git_diff(diff_file=SAMPLE_DIFF_PATH)
        formatted = format_numbered_diff(files, max_chars=50000)
        self.assertIn("=== FILE: auth_service.py (+23/-1) ===", formatted)
        self.assertIn("=== FILE: worker.py (+20/-3) ===", formatted)
        self.assertIn("[L35 +]     revoked = store.delete_all_sessions(target_user_id)", formatted)
        self.assertIn("[L22 +]     for idx in range(1, min(len(jobs), max_items)):", formatted)
        self.assertIn("[L23 -]     return (now - created_at).total_seconds() >= SESSION_TTL_SECONDS", formatted)

        limit = 320
        truncated = format_numbered_diff(files, max_chars=limit)
        self.assertLessEqual(len(truncated), limit)
        self.assertIn("TRUNCATED", truncated)
        self.assertIn(f"exceeded {limit} chars", truncated)

        # Binary file formatting
        bin_files = parse_unified_diff(
            "diff --git a/img.bin b/img.bin\nBinary files a/img.bin and b/img.bin differ\n"
        )
        bin_fmt = format_numbered_diff(bin_files)
        self.assertIn("(no text hunks; status=modified)", bin_fmt)

    def test_load_git_diff_live_repo_working_staged_and_base(self) -> None:
        repo = self.work_dir / "git_repo"
        repo.mkdir(parents=True, exist_ok=True)

        def git(*args: str) -> str:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout.strip()

        git("init")
        git("config", "user.email", "qa@example.com")
        git("config", "user.name", "QA Bot")

        app_file = repo / "app.py"
        app_file.write_text("line1 = 1\nline2 = 2\nline3 = 3\n", encoding="utf-8")
        git("add", "app.py")
        git("commit", "-m", "initial commit")
        base_commit = git("rev-parse", "HEAD")

        # 1. Committed change on top of base_commit (for --base check)
        app_file.write_text("line1 = 1\nline2 = 200\nline3 = 3\n", encoding="utf-8")
        git("add", "app.py")
        git("commit", "-m", "change line2")

        # 2. Staged change (for --staged check)
        staged_file = repo / "staged.py"
        staged_file.write_text("STAGED = True\n", encoding="utf-8")
        git("add", "staged.py")

        # 3. Unstaged working tree change (for default working tree diff)
        app_file.write_text("line1 = 1\nline2 = 200\nline3 = 300\n", encoding="utf-8")

        # Working tree diff should see line3 change in app.py
        _, wt_files = load_git_diff(repo_dir=repo)
        self.assertEqual([f.path for f in wt_files], ["app.py"])
        self.assertIn(
            "line3 = 300",
            [ln.text for h in wt_files[0].hunks for ln in h.lines if ln.kind == "add"],
        )

        # Staged diff should see staged.py
        _, staged_files = load_git_diff(repo_dir=repo, staged=True)
        self.assertEqual([f.path for f in staged_files], ["staged.py"])
        self.assertEqual(staged_files[0].status, "added")

        # Base diff should compare base_commit...HEAD (line2 = 200)
        _, base_files = load_git_diff(repo_dir=repo, base=base_commit)
        self.assertEqual([f.path for f in base_files], ["app.py"])
        self.assertIn(
            "line2 = 200",
            [ln.text for h in base_files[0].hunks for ln in h.lines if ln.kind == "add"],
        )


class TestStaticChecks(_WorkDirMixin):
    """Tests for all 6 deterministic static checks, redaction, and false-positive guards."""

    def _diff_for_file(self, filename: str, added_lines: list[str]) -> list[FileDiff]:
        body = [f"+{line}" for line in added_lines]
        diff_text = "\n".join(
            [
                f"diff --git a/{filename} b/{filename}",
                "new file mode 100644",
                "--- /dev/null",
                f"+++ b/{filename}",
                f"@@ -0,0 +1,{len(added_lines)} @@",
                *body,
            ]
        )
        return parse_unified_diff(diff_text)

    def test_all_six_checks_and_complete_secret_redaction(self) -> None:
        raw_gh_secret = "ghp_" + "AbCdEfGhIjKlMnOpQrSt1234"
        raw_pw_secret = "ProdPass" + "987654321"
        hardcoded_posix = "/" + "Users" + "/alice/private/cache.db"

        lines = [
            f'TOKEN = "{raw_gh_secret}"',
            f'DB_PASSWORD = "{raw_pw_secret}"',
            'subprocess.run("ls -la", shell=True)',
            "try:",
            "    do_work()",
            "except ValueError:",
            "    pass",
            f'CACHE_PATH = "{hardcoded_posix}"',
            "breakpoint()",
        ]
        # Pad to >= 25 added code lines so MISSING_TESTS also fires
        lines.extend(f"val_{i} = {i}" for i in range(20))

        files = self._diff_for_file("service.py", lines)
        findings = run_static_checks(files)
        categories = {f.category for f in findings}

        self.assertEqual(
            categories,
            {
                "SECRET_LEAK",
                "SHELL_INJECTION",
                "SILENT_EXCEPT",
                "HARDCODED_PATH",
                "DEBUG_LEFTOVER",
                "MISSING_TESTS",
            },
        )

        # Verify raw secrets NEVER appear in any finding or rendered output format
        receipt = render_terminal_receipt(files, findings, [], None, mode="check")
        md = render_review_markdown(files, findings, [], None, mode="check")
        svg = render_review_svg(files, findings, [], None)
        html_doc = render_review_html(files, findings, [], None, svg_chart=svg, mode="check")

        for secret in (raw_gh_secret, raw_pw_secret):
            for f in findings:
                self.assertNotIn(secret, f.quote)
                self.assertNotIn(secret, f.issue)
            self.assertNotIn(secret, receipt)
            self.assertNotIn(secret, md)
            self.assertNotIn(secret, svg)
            self.assertNotIn(secret, html_doc)

        secret_findings = [f for f in findings if f.category == "SECRET_LEAK"]
        self.assertEqual(len(secret_findings), 2)
        for sf in secret_findings:
            self.assertEqual(sf.severity, "HIGH")
            self.assertIn("[REDACTED]", sf.quote)
            self.assertIn("[REDACTED]", sf.issue)

    def test_shell_injection_variants_and_debug_and_windows_path(self) -> None:
        win_path = "C:\\\\Users\\\\dev\\\\data.db"
        lines = [
            "os.system(cmd)",
            "eval(user_expr)",
            "exec(user_code)",
            "subprocess.Popen(",
            "    cmd,",
            "    shell=True,",
            ")",
            "except KeyError: ...",
            f'WIN_DB = "{win_path}"',
            "pdb.set_trace()",
            'console.log("trace")',
            'print("DEBUG state", state)',
        ]
        files = self._diff_for_file("runner.py", lines)
        findings = run_static_checks(files)
        by_cat: dict[str, list[ReviewFinding]] = {}
        for f in findings:
            by_cat.setdefault(f.category, []).append(f)

        self.assertEqual(len(by_cat["SHELL_INJECTION"]), 4)
        self.assertEqual(len(by_cat["SILENT_EXCEPT"]), 1)
        self.assertEqual(len(by_cat["HARDCODED_PATH"]), 1)
        self.assertEqual(len(by_cat["DEBUG_LEFTOVER"]), 3)

    def test_missing_tests_suppressed_when_test_file_present(self) -> None:
        code_body = [f"+x_{i} = {i}" for i in range(30)]
        diff_text = "\n".join(
            [
                "diff --git a/core.py b/core.py",
                "new file mode 100644",
                "--- /dev/null",
                "+++ b/core.py",
                "@@ -0,0 +1,30 @@",
                *code_body,
                "diff --git a/tests/test_core.py b/tests/test_core.py",
                "new file mode 100644",
                "--- /dev/null",
                "+++ b/tests/test_core.py",
                "@@ -0,0 +1,2 @@",
                "+def test_ok():",
                "+    assert True",
            ]
        )
        files = parse_unified_diff(diff_text)
        findings = run_static_checks(files)
        self.assertNotIn("MISSING_TESTS", {f.category for f in findings})

    def test_placeholders_and_regex_scanner_lines_do_not_false_positive(self) -> None:
        lines = [
            'API_KEY = "your_api_key_here"',
            'SECRET_TOKEN = "changeme_placeholder"',
            'DB_PASSWORD = "example_password"',
            'AUTH_TOKEN = "${AUTH_TOKEN}"',
            'CLIENT_SECRET = "<INSERT_SECRET>"',
            'PASSWD = "dummy_local_val"',
            r'_PAT_SK = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")',
            r'_PAT_GHP = re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b")',
            r'_PAT_SHELL = re.compile(r"shell=True|os\.system\(")',
            "# breakpoint() commented out",
            "// console.log('commented')",
        ]
        files = self._diff_for_file("scanner.py", lines)
        findings = run_static_checks(files)
        self.assertEqual(findings, [])

    def test_redact_secret_snippet_idempotent(self) -> None:
        raw_sk = "sk-" + "LiveKey1234567890abcdef"
        redacted = redact_secret_snippet(f'OPENAI_API_KEY = "{raw_sk}"')
        self.assertNotIn(raw_sk, redacted)
        self.assertEqual(redacted, 'OPENAI_API_KEY = "[REDACTED]"')
        self.assertEqual(redact_secret_snippet(redacted), redacted)


class TestVerifier(unittest.TestCase):
    """Tests for deterministic citation verification across all 6 statuses and edge cases."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        _, cls.sample_files = load_git_diff(diff_file=SAMPLE_DIFF_PATH)
        cls.file_map = {f.path: f for f in cls.sample_files}

    def test_all_six_statuses(self) -> None:
        draft = {
            "summary": "Six-status verification test.",
            "findings": [
                # 1. VERIFIED (exact line)
                {
                    "severity": "HIGH",
                    "category": "SECURITY",
                    "file": "auth_service.py",
                    "line": 35,
                    "quote": "revoked = store.delete_all_sessions(target_user_id)",
                    "issue": "Missing auth check.",
                },
                # 2. WRONG_LINE (verbatim quote exists at worker.py:22, not line 10)
                {
                    "severity": "HIGH",
                    "category": "BUG",
                    "file": "worker.py",
                    "line": 10,
                    "quote": "for idx in range(1, min(len(jobs), max_items)):",
                    "issue": "Off-by-one loop.",
                },
                # 3. PARAPHRASED (token similarity >= 0.45 with auth_service.py:35)
                {
                    "severity": "MEDIUM",
                    "category": "SECURITY",
                    "file": "auth_service.py",
                    "line": 35,
                    "quote": "revoked = store.delete_all_sessions(user_id)",
                    "issue": "Paraphrased quote.",
                },
                # 4. SHORT_QUOTE (< 8 normalized chars)
                {
                    "severity": "LOW",
                    "category": "BUG",
                    "file": "worker.py",
                    "line": 22,
                    "quote": "jobs",
                    "issue": "Too short.",
                },
                # 5. MISSING_FILE (not in diff)
                {
                    "severity": "HIGH",
                    "category": "BUG",
                    "file": "nonexistent_module.py",
                    "line": 5,
                    "quote": "return database.execute(raw_query)",
                    "issue": "File not in diff.",
                },
                # 6. NOT_FOUND (file exists, quote >= 8 chars, completely unrelated)
                {
                    "severity": "HIGH",
                    "category": "SECURITY",
                    "file": "auth_service.py",
                    "line": 40,
                    "quote": "cursor.execute('DROP TABLE accounts CASCADE')",
                    "issue": "Hallucinated SQL.",
                },
            ],
        }
        res = verify_review(json.dumps(draft), self.sample_files)
        self.assertFalse(res.passed)
        self.assertIsNone(res.parse_error)
        self.assertEqual(res.total_findings, 6)
        self.assertEqual(res.verified_findings, 1)
        self.assertEqual(res.dropped_findings, 5)
        self.assertAlmostEqual(res.precision, 1.0 / 6.0, places=4)

        statuses = [c.status for c in res.checks]
        self.assertEqual(
            statuses,
            [
                "VERIFIED",
                "WRONG_LINE",
                "PARAPHRASED",
                "SHORT_QUOTE",
                "MISSING_FILE",
                "NOT_FOUND",
            ],
        )
        self.assertTrue(res.checks[0].verified)
        self.assertEqual(res.checks[0].matched_line, 35)
        self.assertEqual(res.checks[1].matched_line, 22)
        self.assertEqual(res.checks[2].matched_line, 35)
        self.assertGreaterEqual(res.checks[2].best_similarity, 0.45)
        self.assertIsNone(res.checks[5].matched_line)

    def test_empty_findings_passes_cleanly(self) -> None:
        raw = json.dumps({"summary": "No issues found beyond static checks.", "findings": []})
        res = verify_review(raw, self.sample_files)
        self.assertTrue(res.passed)
        self.assertIsNone(res.parse_error)
        self.assertEqual(res.total_findings, 0)
        self.assertEqual(res.verified_findings, 0)
        self.assertEqual(res.dropped_findings, 0)
        self.assertEqual(res.precision, 1.0)
        self.assertEqual(res.score, 1.0)

    def test_ab_path_stripping_and_inner_quote_normalization(self) -> None:
        # worker.py:24 has: job_id = str(job["id"])
        # Use b/ prefix and single quotes instead of double quotes
        draft = {
            "summary": "Path prefix and quote normalization check.",
            "findings": [
                {
                    "severity": "LOW",
                    "category": "BUG",
                    "file": "b/worker.py",
                    "line": 24,
                    "quote": "job_id = str(job['id'])",
                    "issue": "Missing KeyError handling.",
                },
                {
                    "severity": "MEDIUM",
                    "category": "BUG",
                    "file": "a/auth_service.py",
                    "line": 30,
                    "quote": "return failed_attempts <= MAX_LOGIN_ATTEMPTS",
                    "issue": "Off-by-one retry check.",
                },
            ],
        }
        res = verify_review(json.dumps(draft), self.sample_files)
        self.assertTrue(res.passed)
        self.assertEqual(res.verified_findings, 2)
        self.assertEqual(res.checks[0].finding.file, "worker.py")
        self.assertEqual(res.checks[1].finding.file, "auth_service.py")

        # Direct verify_finding with unstripped b/ prefix and curly quotes
        direct = _make_finding(
            source="llm",
            file="b/worker.py",
            line=24,
            quote="job_id = str(job[\u201cid\u201d])",
        )
        chk = verify_finding(direct, self.file_map)
        self.assertTrue(chk.verified)
        self.assertEqual(chk.status, "VERIFIED")
        self.assertEqual(normalize_code('a = "hi"'), normalize_code("a = 'hi'"))

    def test_parse_llm_review_handles_fences_think_and_errors(self) -> None:
        wrapped = (
            "<think>checking lines</think>\n"
            "```json\n"
            '{"summary": "ok", "findings": []}\n'
            "```"
        )
        summary, findings, err = parse_llm_review(wrapped)
        self.assertIsNone(err)
        self.assertEqual(summary, "ok")
        self.assertEqual(findings, [])

        bad = verify_review("not valid json at all", self.sample_files)
        self.assertFalse(bad.passed)
        self.assertIsNotNone(bad.parse_error)
        self.assertEqual(bad.score, 0.0)


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen."""

    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestOllamaClient(unittest.TestCase):
    """Tests for Ollama host resolution, HTTP 400 think fallback, and inline think stripping."""

    def test_resolve_ollama_host(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_ollama_host(), DEFAULT_OLLAMA_HOST)
            self.assertEqual(resolve_ollama_host("127.0.0.1:11434/"), "http://127.0.0.1:11434")
            self.assertEqual(resolve_ollama_host("https://ollama.local:8443/"), "https://ollama.local:8443")

        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "192.168.1.5:11434/"}, clear=True):
            self.assertEqual(resolve_ollama_host(), "http://192.168.1.5:11434")
            self.assertEqual(resolve_ollama_host("http://explicit:9999"), "http://explicit:9999")

    def test_http_400_think_retry_fallback(self) -> None:
        client = OllamaClient(host="http://127.0.0.1:11434")
        seen_payloads: list[dict] = []

        def fake_urlopen(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
            seen_payloads.append(body)
            if len(seen_payloads) == 1:
                raise urllib.error.HTTPError(
                    url="http://127.0.0.1:11434/api/chat",
                    code=400,
                    msg="Bad Request",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error": "model does not support think option"}'),
                )
            return _FakeHTTPResponse(
                {
                    "message": {"content": '{"summary": "ok", "findings": []}'},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 42,
                    "eval_count": 17,
                }
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            resp = client.chat(
                "legacy-model:7b",
                [{"role": "user", "content": "review"}],
                think=False,
            )

        self.assertIsNone(resp.error)
        self.assertEqual(len(seen_payloads), 2)
        self.assertIn("think", seen_payloads[0])
        self.assertEqual(seen_payloads[0]["think"], False)
        self.assertNotIn("think", seen_payloads[1])
        self.assertEqual(resp.content, '{"summary": "ok", "findings": []}')
        self.assertEqual(resp.prompt_eval_count, 42)
        self.assertEqual(resp.eval_count, 17)

    def test_http_400_non_think_error_does_not_retry(self) -> None:
        client = OllamaClient(host="http://127.0.0.1:11434")
        call_count = 0

        def fake_urlopen(req: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            nonlocal call_count
            call_count += 1
            raise urllib.error.HTTPError(
                url="http://127.0.0.1:11434/api/chat",
                code=400,
                msg="Bad Request",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "invalid model name"}'),
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            resp = client.chat("bad:model", [{"role": "user", "content": "hi"}], think=False)

        self.assertEqual(call_count, 1)
        self.assertIsNotNone(resp.error)
        self.assertIn("invalid model name", resp.error or "")

    def test_inline_think_stripping(self) -> None:
        client = OllamaClient(host="http://127.0.0.1:11434")
        fake_resp = _FakeHTTPResponse(
            {
                "message": {
                    "thinking": "field reasoning",
                    "content": '<think>inline step 1\nstep 2</think>\n{"summary": "clean", "findings": []}',
                },
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 100,
                "eval_count": 30,
            }
        )
        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            resp = client.chat("qwen3:8b", [{"role": "user", "content": "hi"}])

        self.assertIsNone(resp.error)
        self.assertEqual(resp.content, '{"summary": "clean", "findings": []}')
        self.assertIn("field reasoning", resp.thinking)
        self.assertIn("inline step 1", resp.thinking)
        self.assertNotIn("<think>", resp.content)


class _ScriptedChatClient:
    """Deterministic scripted ChatClient recording all calls for engine tests."""

    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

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
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "seed": seed,
            }
        )
        if not self._responses:
            raise AssertionError("ScriptedChatClient ran out of scripted responses")
        return self._responses.pop(0)


class TestEngineReportsAndCLI(_WorkDirMixin):
    """Tests for review engine loop mechanics, report renderers, and CLI subcommands."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        _, cls.sample_files = load_git_diff(diff_file=SAMPLE_DIFF_PATH)
        cls.sample_static = run_static_checks(cls.sample_files)

    def _partial_draft(self, suffix: str = "") -> str:
        """Draft with 1 verified finding + 1 hallucinated finding (score = 0.20, passed=False)."""
        return json.dumps(
            {
                "summary": f"Partial draft {suffix}".strip(),
                "findings": [
                    {
                        "severity": "HIGH",
                        "category": "SECURITY",
                        "file": "auth_service.py",
                        "line": 35,
                        "quote": "revoked = store.delete_all_sessions(target_user_id)",
                        "issue": f"Missing auth check {suffix}".strip(),
                    },
                    {
                        "severity": "HIGH",
                        "category": "SECURITY",
                        "file": "auth_service.py",
                        "line": 99,
                        "quote": "cursor.execute('SELECT * FROM bogus_table')",
                        "issue": "Hallucinated finding.",
                    },
                ],
            }
        )

    def _passing_draft(self) -> str:
        return json.dumps(
            {
                "summary": "Clean verified review.",
                "findings": [
                    {
                        "severity": "HIGH",
                        "category": "SECURITY",
                        "file": "auth_service.py",
                        "line": 35,
                        "quote": "revoked = store.delete_all_sessions(target_user_id)",
                        "issue": "Missing auth check.",
                        "fix": "Check requester_id before deleting sessions.",
                    }
                ],
            }
        )

    def _resp(self, content: str, *, error: str | None = None) -> ChatResponse:
        return ChatResponse(
            content=content,
            thinking="",
            done_reason="error" if error else "stop",
            prompt_eval_count=100,
            eval_count=50,
            wall_seconds=0.1,
            error=error,
        )

    def test_best_draft_retention_and_round3_skeptical_critic(self) -> None:
        # Attempt 1 (draft): 1 verified, 1 dropped -> score=0.20 -> becomes best
        # Attempt 2 (repair): breaks with malformed JSON -> score=0.0 -> best MUST stay attempt 1
        # Attempt 3 (critic_repair): invokes critic_model first, then reviewer returns broken/regressed draft
        #   Wait: test both critic invocation AND retention when attempt 3 also fails!
        client = _ScriptedChatClient(
            [
                self._resp(self._partial_draft("v1")),  # Attempt 1 reviewer
                self._resp("{{{not valid json"),  # Attempt 2 reviewer (breaks!)
                self._resp("- KEEP auth_service.py:35\n- DELETE line 99"),  # Attempt 3 CRITIC
                self._resp("", error="Simulated timeout"),  # Attempt 3 reviewer (fails!)
            ]
        )
        config = ReviewConfig(
            model="reviewer:12b",
            critic_model="critic:8b",
            max_attempts=3,
            cooldown_seconds=0.0,
            use_caffeinate=False,
        )
        attempts, best = run_llm_review(
            client=client,
            files=self.sample_files,
            static_findings=self.sample_static,
            out_dir=self.work_dir / "run_best",
            config=config,
        )

        self.assertEqual(len(attempts), 3)
        self.assertEqual([a.mode for a in attempts], ["draft", "repair", "critic_repair"])

        # Best draft retained from Attempt 1 despite Attempt 2 parse error and Attempt 3 model error
        self.assertEqual(best.attempt, 1)
        self.assertTrue(attempts[0].is_new_best)
        self.assertFalse(attempts[1].is_new_best)
        self.assertFalse(attempts[2].is_new_best)
        self.assertEqual(best.verification.verified_findings, 1)

        # Round 3 invoked the skeptical critic model and passed critic notes into reviewer prompt
        self.assertFalse(attempts[0].critic_used)
        self.assertFalse(attempts[1].critic_used)
        self.assertTrue(attempts[2].critic_used)
        self.assertEqual(attempts[2].critic_model, "critic:8b")
        self.assertIn("KEEP auth_service.py:35", attempts[2].critic_notes)

        # 4 total client calls: rev1, rev2, critic3, rev3
        self.assertEqual([c["model"] for c in client.calls], ["reviewer:12b", "reviewer:12b", "critic:8b", "reviewer:12b"])
        rev3_user_prompt = client.calls[3]["messages"][1]["content"]
        self.assertIn("SKEPTICAL CRITIC AUDIT:", rev3_user_prompt)
        self.assertIn("KEEP auth_service.py:35", rev3_user_prompt)

    def test_dup_streak_ge_2_triggers_fresh_restart(self) -> None:
        identical_bad = self._partial_draft("stuck")
        client = _ScriptedChatClient(
            [
                self._resp(identical_bad),  # Attempt 1: seen, dup=False, streak=0
                self._resp(identical_bad),  # Attempt 2: dup=True, streak=1
                self._resp("- DELETE line 99"),  # Attempt 3 critic
                self._resp(identical_bad),  # Attempt 3: dup=True, streak=2
                self._resp(self._passing_draft()),  # Attempt 4: mode=restart -> PASS!
            ]
        )
        config = ReviewConfig(
            model="reviewer:12b",
            critic_model="critic:8b",
            max_attempts=4,
            cooldown_seconds=0.0,
            use_caffeinate=False,
        )
        attempts, best = run_llm_review(
            client=client,
            files=self.sample_files,
            static_findings=self.sample_static,
            out_dir=self.work_dir / "run_restart",
            config=config,
        )

        self.assertEqual(len(attempts), 4)
        self.assertEqual([a.mode for a in attempts], ["draft", "repair", "critic_repair", "restart"])
        self.assertFalse(attempts[0].duplicate)
        self.assertTrue(attempts[1].duplicate)
        self.assertTrue(attempts[2].duplicate)
        self.assertFalse(attempts[3].critic_used)
        self.assertTrue(attempts[3].verification.passed)
        self.assertEqual(best.attempt, 4)

    def test_compute_grade_a_through_f(self) -> None:
        low = _make_finding(severity="LOW")
        med1 = _make_finding(finding_id=2, severity="MEDIUM")
        med2 = _make_finding(finding_id=3, severity="MEDIUM")
        high1 = _make_finding(finding_id=4, severity="HIGH")
        high2 = _make_finding(finding_id=5, severity="HIGH")

        self.assertEqual(compute_grade([], []), "A")
        self.assertEqual(compute_grade([low], []), "B")
        self.assertEqual(compute_grade([low], [low]), "B")
        self.assertEqual(compute_grade([med1], [low]), "C")
        self.assertEqual(compute_grade([med1, med2], []), "D")
        self.assertEqual(compute_grade([high1], []), "D")
        self.assertEqual(compute_grade([high1], [high2]), "F")

    def test_svg_valid_xml_receipt_74_chars_and_html_escaping(self) -> None:
        xss = '<script>alert("xss & bad")</script>'
        tricky_finding = _make_finding(
            severity="HIGH",
            category="SECURITY",
            file="very/deeply/nested/path/with/long_name_module.py",
            line=123,
            quote=f"render({xss}) # " + ("x" * 120),
            issue=f"Unescaped payload {xss} causes XSS & injection " + ("detail " * 40),
            fix=f"Use html.escape({xss}) before rendering.",
        )

        # Build a realistic 2-attempt record with a dropped hallucination containing XSS characters
        v1 = verify_review(
            json.dumps(
                {
                    "summary": f"Summary with {xss}",
                    "findings": [
                        {
                            "severity": "HIGH",
                            "category": "SECURITY",
                            "file": "auth_service.py",
                            "line": 99,
                            "quote": f"bad_call({xss})",
                            "issue": f"Bad issue {xss}",
                        }
                    ],
                }
            ),
            self.sample_files,
        )
        v2 = verify_review(self._passing_draft(), self.sample_files)

        att1 = AttemptRecord(
            attempt=1,
            mode="draft",
            model="test:1b",
            critic_model=None,
            temperature=0.2,
            wall_seconds=1.1,
            eval_count=80,
            draft_hash="aaaa1111",
            duplicate=False,
            critic_used=False,
            critic_error=None,
            critic_notes="",
            raw_content="{}",
            verification=v1,
            is_new_best=True,
        )
        att2 = AttemptRecord(
            attempt=2,
            mode="repair",
            model="test:1b",
            critic_model=None,
            temperature=0.3,
            wall_seconds=0.9,
            eval_count=75,
            draft_hash="bbbb2222",
            duplicate=False,
            critic_used=False,
            critic_error=None,
            critic_notes="",
            raw_content="{}",
            verification=v2,
            is_new_best=True,
        )

        # 1. Strict 74-char receipt width on every line (both static-only and full review)
        for receipt in (
            render_terminal_receipt(self.sample_files, [tricky_finding], [], None, mode="check"),
            render_terminal_receipt(self.sample_files, [tricky_finding], [att1, att2], att2, mode="review"),
        ):
            receipt_lines = receipt.splitlines()
            self.assertGreater(len(receipt_lines), 10)
            for idx, line in enumerate(receipt_lines, start=1):
                self.assertEqual(
                    len(line),
                    74,
                    f"Receipt line {idx} width was {len(line)}, expected 74: {line!r}",
                )

        # 2. Valid XML SVG (both static-only and multi-attempt)
        svg_static = render_review_svg(self.sample_files, [tricky_finding], [], None)
        svg_full = render_review_svg(self.sample_files, [tricky_finding], [att1, att2], att2)
        for svg in (svg_static, svg_full):
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"))

        # 3. HTML escaping: raw <script> must never appear unescaped
        html_doc = render_review_html(
            self.sample_files,
            [tricky_finding],
            [att1, att2],
            att2,
            svg_chart=svg_full,
            mode="review",
        )
        self.assertNotIn("<script>alert(", html_doc)
        self.assertIn("&lt;script&gt;alert(&quot;xss &amp; bad&quot;)&lt;/script&gt;", html_doc)

        # 4. write_all_reports writes all expected files
        out_dir = self.work_dir / "reports_out"
        artifacts = write_all_reports(
            files=self.sample_files,
            static_findings=[tricky_finding],
            attempts=[att1, att2],
            best=att2,
            out_dir=out_dir,
            mode="review",
        )
        self.assertTrue(Path(artifacts["markdown_path"]).is_file())
        self.assertTrue(Path(artifacts["html_path"]).is_file())
        self.assertTrue(Path(artifacts["svg_path"]).is_file())

    def test_cli_demo_check_and_verify(self) -> None:
        # 1. CLI `demo`
        demo_out = self.work_dir / "cli_demo_out"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo", "--out", str(demo_out)])
        self.assertEqual(rc, 0)
        demo_stdout = buf.getvalue()
        self.assertIn("PR RISK RECEIPT", demo_stdout)
        self.assertTrue((demo_out / "review.md").is_file())
        self.assertTrue((demo_out / "review.html").is_file())
        self.assertTrue((demo_out / "chart_review.svg").is_file())
        self.assertTrue((demo_out / "attempts.jsonl").is_file())
        ET.fromstring((demo_out / "chart_review.svg").read_text(encoding="utf-8"))

        # 2. CLI `check --fail-on HIGH` (exit 2) vs `--fail-on NONE` (exit 0)
        buf_high = io.StringIO()
        with contextlib.redirect_stdout(buf_high):
            rc_high = cli_main(["check", "--diff", str(SAMPLE_DIFF_PATH), "--fail-on", "HIGH"])
        self.assertEqual(rc_high, 2)

        svg_out = self.work_dir / "check.svg"
        html_out = self.work_dir / "check.html"
        buf_none = io.StringIO()
        with contextlib.redirect_stdout(buf_none):
            rc_none = cli_main(
                [
                    "check",
                    "--diff",
                    str(SAMPLE_DIFF_PATH),
                    "--fail-on",
                    "NONE",
                    "--svg",
                    str(svg_out),
                    "--html",
                    str(html_out),
                ]
            )
        self.assertEqual(rc_none, 0)
        self.assertTrue(svg_out.is_file())
        self.assertTrue(html_out.is_file())
        ET.fromstring(svg_out.read_text(encoding="utf-8"))
        for line in buf_none.getvalue().strip().splitlines():
            self.assertEqual(len(line), 74)

        buf_json = io.StringIO()
        with contextlib.redirect_stdout(buf_json):
            rc_json = cli_main(["check", "--diff", str(SAMPLE_DIFF_PATH), "--fail-on", "NONE", "--json"])
        self.assertEqual(rc_json, 0)
        check_data = json.loads(buf_json.getvalue())
        self.assertEqual(check_data["grade"], "F")
        self.assertEqual(len(check_data["static_findings"]), 6)

        buf_md = io.StringIO()
        with contextlib.redirect_stdout(buf_md):
            rc_md = cli_main(["check", "--diff", str(SAMPLE_DIFF_PATH), "--fail-on", "NONE", "--markdown"])
        self.assertEqual(rc_md, 0)
        self.assertIn("# diff-cite PR Risk Audit", buf_md.getvalue())

        # 3. CLI `verify`: exit 0 on valid draft, exit 2 on hallucinated draft
        valid_draft = self.work_dir / "valid_draft.json"
        valid_draft.write_text(self._passing_draft(), encoding="utf-8")

        hallucinated_draft = self.work_dir / "hallucinated_draft.json"
        hallucinated_draft.write_text(self._partial_draft("bad"), encoding="utf-8")

        buf_v_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_v_ok):
            rc_v_ok = cli_main(
                ["verify", "--diff", str(SAMPLE_DIFF_PATH), "--draft", str(valid_draft)]
            )
        self.assertEqual(rc_v_ok, 0)
        self.assertIn("VERIFICATION: PASS", buf_v_ok.getvalue())

        buf_v_bad = io.StringIO()
        with contextlib.redirect_stdout(buf_v_bad):
            rc_v_bad = cli_main(
                ["verify", "--diff", str(SAMPLE_DIFF_PATH), "--draft", str(hallucinated_draft), "--json"]
            )
        self.assertEqual(rc_v_bad, 2)
        v_payload = json.loads(buf_v_bad.getvalue())
        self.assertFalse(v_payload["passed"])
        self.assertEqual(v_payload["dropped_findings"], 1)


if __name__ == "__main__":
    unittest.main()
