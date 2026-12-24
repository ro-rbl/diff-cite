#!/usr/bin/env python3
"""shed-safe live Ollama smoke test for diff-cite (gemma4:12b --no-think + qwen3:8b critic).

Usage:
  shed run -- python3 scripts/smoke_test_shed.py
  python3 scripts/smoke_test_shed.py --via-shed
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from diff_cite.cli import main  # noqa: E402


def build_review_args() -> list[str]:
    return [
        "review",
        "--diff",
        str(ROOT / "examples" / "sample_pr.diff"),
        "--model",
        "gemma4:12b",
        "--critic-model",
        "qwen3:8b",
        "--no-think",
        "--max-attempts",
        "4",
        "--temperature",
        "0.2",
        "--repeat-penalty",
        "1.03",
        "--fail-on",
        "NONE",
        "--out",
        str(ROOT / "runs" / "smoke_test_gemma4"),
    ]


def run_via_shed() -> int:
    shed_bin = shutil.which("shed")
    if not shed_bin:
        print("Error: `shed` binary not found on PATH.", file=sys.stderr)
        return 1
    cmd = [shed_bin, "run", "--", sys.executable, str(Path(__file__).resolve())]
    proc = subprocess.run(cmd, cwd=str(ROOT), shell=False, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    if "--via-shed" in sys.argv[1:]:
        raise SystemExit(run_via_shed())
    raise SystemExit(main(build_review_args()))
