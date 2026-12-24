# diff-cite

**100% local, zero-dependency git diff & PR reviewer — every single LLM finding MUST cite an exact file, line number, and verbatim code quote from the unified diff, or it is deterministically rejected and thrown into the Audit Appendix.**

Built on our empirical [`sleep-scale`](https://github.com/ro-rbl/sleep-scale) Exp 7 finding and [`cite-or-die`](https://github.com/ro-rbl/cite-or-die) verification architecture: combine instant deterministic static checks, a local Ollama reviewer + skeptical critic loop, and a strict hunk-line quote verifier — with **zero `pip install`**, **zero cloud code uploads**, and **zero hallucinated line numbers**.

![Demo PR Risk Receipt SVG](examples/demo_chart.svg)

## Real Live Results (M4 MacBook Air, 24 GB Local Ollama)

Evaluated on [`examples/sample_pr.diff`](examples/sample_pr.diff) (`+43 / -4` across 2 files; 6 deterministic static findings auto-caught in `< 0.1s`, all secrets redacted to `[REDACTED]`):

| Model | Static Findings | LLM Verified | Hallucinations Dropped | Tries | Wall Time | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`gemma4:12b --no-think`** *(default)* | **6/6** | **2/2 (100%)** | **0** | **1** | **64.3s** | Best signal: caught both novel logic bugs (`worker.py:22` off-by-one + `worker.py:30` mutable default), zero static duplicates |
| **`qwen3:4b-instruct`** *(2.5 GB)* | **6/6** | **3/3 (100%)** | **0** | **1** | **29.4s** | Fastest option: 100% verbatim citations on Try #1 (1 novel logic bug + 2 static elaborations) |
| `gpt-oss:20b` *(`num_predict=2048`)* | **6/6** | `0/0` *(trunc)* | 0 | 4 | — | Thinking tokens exhausted `2048` cap (`eval=2048` on 3 tries) — use `--no-think` or `--num-predict 4096+` for reasoning models |

## Why diff-cite?

AI code reviewers routinely invent line numbers, paraphrase code that isn't in the diff, or hallucinate vulnerabilities in files you never touched. `diff-cite` enforces a **CITE-OR-DIE** contract on every finding:

1. **Instant Deterministic Static Checks (`diff_cite/static_checks.py`)** — Zero-LLM scan of added hunk lines catching leaked secret tokens (auto-redacted to `[REDACTED]`), `subprocess(..., shell=True)` / `os.system` / `eval` / `exec`, silent `except Exception: pass`, hardcoded local user home paths, leftover `breakpoint()` / debug prints, and large code diffs without accompanying test files.
2. **Unified Diff Parser & Numbered Hunk Formatter (`diff_cite/diff_parser.py`)** — Parses standard `git diff` output or standalone `.diff` files into exact `[L<n> +]`, `[L<n> -]`, and context line records.
3. **Deterministic Hunk-Line Verifier (`diff_cite/verifier.py`)** — Checks every LLM finding verbatim against the exact cited file and line number in the diff. Flags:
   - `VERIFIED` — exact verbatim code quote confirmed at `file:line`
   - `WRONG_LINE` — quote exists verbatim on a *different* diff line (reports exact line number)
   - `PARAPHRASED` — high token similarity (`>= 0.45`) but altered code wording
   - `SHORT_QUOTE` — quote too short (`< 8` chars) to prevent verifier gaming
   - `MISSING_FILE` / `NOT_FOUND` — hallucinated file or invented code line (dropped!)
4. **Exp 7 Best-Draft + Skeptical Critic Loop (`diff_cite/engine.py`)** — Round 1 drafts; Round 2 runs fast surgical repair from verifier diagnostics; Round 3+ escalates to a skeptical critic (`qwen3:8b`); duplicate-hash breaker restarts only on `dup_streak >= 2`; never blindly discards the best draft; checkpoints every attempt with `flush()` + `fsync()` under an exclusive `fcntl.flock` `.lock`.
5. **Audit-Grade Reports (`diff_cite/report.py`)** — Emits a 74-char boxed ASCII **PR Risk Receipt**, standalone dark-mode **SVG**, **Markdown**, and **HTML** reports — keeping ONLY 100% verified findings in the main report and logging every rejected hallucination in an **Audit Appendix: Dropped Hallucinations**.

## Quick Start

```bash
# 1. Run deterministic 2-round offline demo (hallucination caught -> self-repaired -> PR Risk Receipt)
python3 run.py demo

# 2. Instant zero-LLM static risk check on live git diff or a .diff file (CI gate with --fail-on)
python3 run.py check --diff examples/sample_pr.diff --fail-on HIGH
python3 run.py check --staged --fail-on HIGH
python3 run.py check --base main --markdown --svg pr_risk.svg --html pr_risk.html

# 3. Deterministically verify any LLM JSON review against a diff (100% offline)
python3 run.py verify --diff examples/sample_pr.diff --draft my_review.json

# 4. Run full local Ollama review (gemma4:12b reviewer + qwen3:8b skeptical critic)
python3 run.py review \
  --diff examples/sample_pr.diff \
  --model gemma4:12b \
  --critic-model qwen3:8b \
  --no-think \
  --out runs/latest
```

## PR Risk Grading Rubric

| Grade | Verified Findings Threshold (Static + Verified LLM) |
| :---: | :--- |
| **A** | `0` findings |
| **B** | `LOW` findings only |
| **C** | `1` `MEDIUM` finding (`0` `HIGH`) |
| **D** | `2+` `MEDIUM` findings or `1` `HIGH` finding |
| **F** | `2+` `HIGH` findings |

CI gating via `--fail-on HIGH|MEDIUM|LOW|NONE` returns exit code `2` whenever any verified finding meets or exceeds the configured severity.

## Live Smoke Test via `shed`

```bash
shed run -- python3 scripts/smoke_test_shed.py
```

## Running Tests

```bash
python3 -m unittest discover -s tests -t . -v
```

## Related Zero-Dep Local AI Tools

- **[sleep-scale](https://github.com/ro-rbl/sleep-scale)** — Local Ollama test-time compute scaling harness (20 Python tasks, 6 strategies, Exp 7 best-draft critic loop).
- **[think-trim](https://github.com/ro-rbl/think-trim)** — Quantify wasted `<think>` tokens across local reasoning models and compute tighter `num_predict` cutoffs.
- **[mcp-diet](https://github.com/ro-rbl/mcp-diet)** — Audit MCP server token-tax receipts, bloat/overlap flags, and context savings 100% locally.
- **[cite-or-die](https://github.com/ro-rbl/cite-or-die)** — Local zero-dep deep research over private PDFs & records with deterministic verbatim quote verification.
- **License:** [MIT](LICENSE)
