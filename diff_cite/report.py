"""Render diff-cite PR risk audits as 74-char ASCII Receipt, dark-mode SVG, Markdown, and HTML."""

from __future__ import annotations

import html
import textwrap
from pathlib import Path

from .models import AttemptRecord, FileDiff, FindingCheck, ReviewFinding

RECEIPT_INNER = 70  # Total line width = 70 + 4 ('| ' and ' |') = 74 chars

_SEVERITY_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}

_GRADE_COLORS = {
    "A": "#3fb950",
    "B": "#58a6ff",
    "C": "#d29922",
    "D": "#db6d28",
    "F": "#f85149",
}

_SEV_COLORS = {
    "HIGH": "#f85149",
    "MEDIUM": "#d29922",
    "LOW": "#58a6ff",
}


def _norm_sev(severity: str) -> str:
    upper = (severity or "LOW").strip().upper()
    if upper in ("HIGH", "MEDIUM", "LOW"):
        return upper
    if upper in ("MED", "WARN", "WARNING"):
        return "MEDIUM"
    if upper in ("CRIT", "CRITICAL", "ERROR"):
        return "HIGH"
    return "LOW"


def _verified_llm_findings(best: AttemptRecord | None) -> list[ReviewFinding]:
    if best is None:
        return []
    return [c.finding for c in best.verification.checks if c.verified]


def _all_dropped_checks(
    attempts: list[AttemptRecord],
    best: AttemptRecord | None,
) -> list[tuple[int, str, FindingCheck]]:
    """Collect dropped LLM findings across all attempts (attempt_num, mode, check)."""
    items: list[tuple[int, str, FindingCheck]] = []
    if attempts:
        for rec in attempts:
            for chk in rec.verification.checks:
                if not chk.verified:
                    items.append((rec.attempt, rec.mode, chk))
    elif best is not None:
        for chk in best.verification.checks:
            if not chk.verified:
                items.append((best.attempt, best.mode, chk))
    return items


def _severity_counts(findings: list[ReviewFinding]) -> dict[str, int]:
    counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for f in findings:
        counts[_norm_sev(f.severity)] += 1
    return counts


def _sorted_findings(findings: list[ReviewFinding]) -> list[ReviewFinding]:
    return sorted(
        findings,
        key=lambda f: (_SEVERITY_RANK.get(_norm_sev(f.severity), 9), f.file, f.line, f.source, f.finding_id),
    )


def _diff_totals(files: list[FileDiff]) -> tuple[int, int, int]:
    return (
        len(files),
        sum(f.added_count for f in files),
        sum(f.deleted_count for f in files),
    )


def compute_grade(static_findings: list[ReviewFinding], verified_llm: list[ReviewFinding]) -> str:
    """Compute PR risk grade: A=0, B=LOW only, C=1 MEDIUM, D=2+ MEDIUM or 1 HIGH, F=2+ HIGH."""
    combined = [*static_findings, *verified_llm]
    if not combined:
        return "A"
    counts = _severity_counts(combined)
    high = counts["HIGH"]
    medium = counts["MEDIUM"]
    if high >= 2:
        return "F"
    if high == 1 or medium >= 2:
        return "D"
    if medium == 1:
        return "C"
    return "B"


def _trunc(text: str, width: int, *, preserve_indent: bool = False) -> str:
    raw = text.replace("\r", " ").replace("\n", " ")
    if preserve_indent:
        lead = len(raw) - len(raw.lstrip(" "))
        clean = (" " * lead) + " ".join(raw.lstrip(" ").split())
    else:
        clean = " ".join(raw.split())
    if width <= 0:
        return ""
    if len(clean) <= width:
        return clean
    if width <= 3:
        return clean[:width]
    return clean[: width - 3] + "..."


def _row(text: str) -> str:
    return f"| {_trunc(text, RECEIPT_INNER, preserve_indent=True):<{RECEIPT_INNER}} |"


def _row_lr(left: str, right: str) -> str:
    clean_l = " ".join(left.split())
    clean_r = " ".join(right.split())
    gap = RECEIPT_INNER - len(clean_l) - len(clean_r)
    if gap >= 1:
        return f"| {clean_l}{' ' * gap}{clean_r} |"
    avail = max(0, RECEIPT_INNER - len(clean_r) - 1)
    return _row(f"{_trunc(clean_l, avail)} {clean_r}")


def _row_center(text: str) -> str:
    clipped = _trunc(text, RECEIPT_INNER)
    pad = RECEIPT_INNER - len(clipped)
    left = pad // 2
    right = pad - left
    return f"| {' ' * left}{clipped}{' ' * right} |"


def _double_border() -> str:
    return "+" + "=" * (RECEIPT_INNER + 2) + "+"


def _single_border() -> str:
    return "+" + "-" * (RECEIPT_INNER + 2) + "+"


def _wrap_rows(text: str, *, subsequent_indent: str = "       ", max_lines: int = 3) -> list[str]:
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    wrapped = textwrap.wrap(
        clean,
        width=RECEIPT_INNER,
        subsequent_indent=subsequent_indent,
        break_long_words=True,
        break_on_hyphens=False,
    )
    if not wrapped:
        return [_row("")]
    if len(wrapped) > max_lines:
        keep = wrapped[:max_lines]
        last = keep[-1].rstrip()
        if len(last) > RECEIPT_INNER - 3:
            last = last[: RECEIPT_INNER - 3].rstrip()
        keep[-1] = last + "..."
        wrapped = keep
    return [_row(line) for line in wrapped]


def render_terminal_receipt(
    files: list[FileDiff],
    static_findings: list[ReviewFinding],
    attempts: list[AttemptRecord],
    best: AttemptRecord | None,
    mode: str = "review",
) -> str:
    """Render a crisp 74-char boxed ASCII PR RISK RECEIPT."""
    verified_llm = _verified_llm_findings(best)
    all_verified = _sorted_findings([*static_findings, *verified_llm])
    sev = _severity_counts(all_verified)
    grade = compute_grade(static_findings, verified_llm)
    n_files, n_add, n_del = _diff_totals(files)

    dropped_entries = _all_dropped_checks(attempts, best)
    dropped_total = len(dropped_entries)
    dropped_final = best.verification.dropped_findings if best is not None else 0

    if best is None:
        llm_verified_str = "0 (static-only)"
        dropped_str = "0 (static-only)"
    else:
        llm_verified_str = (
            f"{best.verification.verified_findings}/{best.verification.total_findings} "
            f"({best.verification.precision * 100:.0f}% prec)"
        )
        dropped_str = f"{dropped_total} caught ({dropped_final} in final)"

    lines: list[str] = [
        _double_border(),
        _row_center("PR RISK RECEIPT"),
        _row_center("diff-cite :: 100% local deterministic hunk-line verification"),
        _double_border(),
        _row_lr(f"MODE: {mode}", f"FILES / LINES: {n_files} file(s) (+{n_add} / -{n_del})"),
        _single_border(),
        _row_lr("STATIC FINDINGS", str(len(static_findings))),
        _row_lr("LLM VERIFIED FINDINGS", llm_verified_str),
        _row_lr("HALLUCINATIONS DROPPED", dropped_str),
        _row_lr(
            "SEVERITY BREAKDOWN",
            f"HIGH: {sev['HIGH']}   MED: {sev['MEDIUM']}   LOW: {sev['LOW']}",
        ),
    ]

    if attempts:
        lines.extend([_single_border(), _row("LLM VERIFICATION LOOP")])
        for rec in attempts:
            v = rec.verification
            flags: list[str] = []
            if rec.critic_used:
                flags.append("CRITIC")
            if rec.duplicate:
                flags.append("DUP")
            if rec.is_new_best:
                flags.append("BEST")
            if v.passed:
                flags.append("PASS")
            flag_txt = f" [{','.join(flags)}]" if flags else ""
            left = f"Try {rec.attempt} ({rec.mode})"
            right = (
                f"{v.verified_findings}/{v.total_findings} ok, "
                f"{v.dropped_findings} drop ({v.precision * 100:.0f}%){flag_txt}"
            )
            lines.append(_row_lr(left, right))

    lines.extend([_single_border(), _row(f"VERIFIED FINDINGS ({len(all_verified)})")])
    if not all_verified:
        lines.append(_row("  (none - clean diff)"))
    else:
        for f in all_verified:
            sev_tag = _norm_sev(f.severity)
            loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
            q_short = _trunc(f.quote, 36) if f.quote else "(file-level)"
            entry = f'[{sev_tag}] {loc} "{q_short}" -> {f.issue}'
            lines.extend(_wrap_rows(entry, subsequent_indent="       ", max_lines=3))

    if dropped_entries:
        lines.extend([_single_border(), _row(f"HALLUCINATIONS CAUGHT & DROPPED ({dropped_total})")])
        for att_num, _, chk in dropped_entries[:4]:
            f = chk.finding
            loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
            lines.append(_row(f"  x [try #{att_num} {chk.status}] {loc} :: {_trunc(f.quote or f.issue, 38)}"))
        if dropped_total > 4:
            lines.append(_row(f"  ... +{dropped_total - 4} more dropped claim(s) in report appendix"))

    lines.extend(
        [
            _double_border(),
            _row_lr(
                f"GRADE: [ {grade} ]",
                f"HIGH:{sev['HIGH']}  MED:{sev['MEDIUM']}  LOW:{sev['LOW']}  DROPPED:{dropped_total}",
            ),
            _double_border(),
        ]
    )
    return "\n".join(lines)


def render_review_svg(
    files: list[FileDiff],
    static_findings: list[ReviewFinding],
    attempts: list[AttemptRecord],
    best: AttemptRecord | None,
) -> str:
    """Render a standalone dark-mode (#0d1117) SVG chart of severity distribution and LLM verification precision."""
    verified_llm = _verified_llm_findings(best)
    all_verified = [*static_findings, *verified_llm]
    sev = _severity_counts(all_verified)
    grade = compute_grade(static_findings, verified_llm)
    n_files, n_add, n_del = _diff_totals(files)

    dropped_entries = _all_dropped_checks(attempts, best)
    dropped_total = len(dropped_entries)
    final_prec = (best.verification.precision * 100.0) if best is not None else 100.0
    grade_color = _GRADE_COLORS.get(grade, "#58a6ff")

    width = 860
    height = 470

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="diff-cite PR Risk Receipt">',
        "<defs>",
        '<linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">',
        '<stop offset="0%" stop-color="#0d1117"/>',
        '<stop offset="100%" stop-color="#090c10"/>',
        "</linearGradient>",
        "<style>",
        ".mono{font-family:'SFMono-Regular',Consolas,'Liberation Mono',Menlo,monospace;}",
        ".title{font-size:20px;font-weight:700;fill:#f0f6fc;letter-spacing:0.8px;}",
        ".sub{font-size:12px;fill:#8b949e;}",
        ".kpi-lbl{font-size:10px;fill:#8b949e;letter-spacing:0.7px;}",
        ".kpi-val{font-size:20px;font-weight:700;fill:#f0f6fc;}",
        ".sec{font-size:11px;font-weight:700;fill:#8b949e;letter-spacing:0.9px;}",
        ".lbl{font-size:12px;fill:#e6edf3;font-weight:600;}",
        ".muted{font-size:11px;fill:#8b949e;}",
        ".val{font-size:12px;fill:#c9d1d9;font-weight:600;}",
        "</style>",
        "</defs>",
        f'<rect width="{width}" height="{height}" rx="14" fill="url(#bgGrad)"/>',
        f'<rect x="16" y="16" width="{width - 32}" height="{height - 32}" rx="10" '
        'fill="#161b22" stroke="#30363d" stroke-width="1.2"/>',
        # Header
        '<text x="40" y="54" class="mono title">DIFF-CITE :: PR RISK RECEIPT</text>',
        f'<text x="40" y="75" class="mono sub">'
        f'{html.escape(f"{n_files} file(s) changed (+{n_add} / -{n_del}) · {len(static_findings)} static · {len(verified_llm)} verified LLM")}'
        "</text>",
        # Grade badge
        f'<rect x="738" y="34" width="82" height="50" rx="8" fill="#0d1117" stroke="{grade_color}" stroke-width="2"/>',
        '<text x="779" y="51" text-anchor="middle" class="mono kpi-lbl">GRADE</text>',
        f'<text x="779" y="76" text-anchor="middle" class="mono" font-size="24" font-weight="700" fill="{grade_color}">'
        f"{html.escape(grade)}</text>",
        # KPI Cards
        '<line x1="40" y1="96" x2="820" y2="96" stroke="#21262d" stroke-width="1"/>',
    ]

    kpis = [
        ("VERIFIED FINDINGS", str(len(all_verified)), "#f0f6fc"),
        ("STATIC / LLM", f"{len(static_findings)} / {len(verified_llm)}", "#58a6ff"),
        ("HALLUCINATIONS DROPPED", str(dropped_total), "#f85149" if dropped_total > 0 else "#3fb950"),
        ("FINAL PRECISION", f"{final_prec:.0f}%" if best is not None else "STATIC", "#3fb950" if final_prec >= 99.9 else "#d29922"),
    ]
    card_w = 185
    card_gap = 13
    for idx, (label, val, col) in enumerate(kpis):
        cx = 40 + idx * (card_w + card_gap)
        parts.append(
            f'<rect x="{cx}" y="110" width="{card_w}" height="62" rx="8" fill="#0d1117" stroke="#21262d" stroke-width="1"/>'
        )
        parts.append(f'<text x="{cx + 14}" y="130" class="mono kpi-lbl">{html.escape(label)}</text>')
        parts.append(
            f'<text x="{cx + 14}" y="158" class="mono kpi-val" fill="{col}">{html.escape(val)}</text>'
        )

    # Left Panel: Severity Distribution
    parts.append('<rect x="40" y="190" width="375" height="224" rx="8" fill="#0d1117" stroke="#21262d" stroke-width="1"/>')
    parts.append('<text x="58" y="216" class="mono sec">SEVERITY DISTRIBUTION (VERIFIED)</text>')

    max_sev = max(1, sev["HIGH"], sev["MEDIUM"], sev["LOW"])
    total_v = max(1, len(all_verified))
    bar_x = 132
    bar_max_w = 210
    for idx, sev_name in enumerate(("HIGH", "MEDIUM", "LOW")):
        y = 248 + idx * 52
        cnt = sev[sev_name]
        color = _SEV_COLORS[sev_name]
        bw = (cnt / max_sev) * bar_max_w if cnt > 0 else 4.0
        pct = (cnt / total_v) * 100.0 if all_verified else 0.0
        parts.append(f'<text x="58" y="{y + 15}" class="mono lbl" fill="{color}">{sev_name}</text>')
        parts.append(f'<rect x="{bar_x}" y="{y}" width="{bar_max_w}" height="22" rx="4" fill="#161b22"/>')
        parts.append(
            f'<rect x="{bar_x}" y="{y}" width="{bw:.1f}" height="22" rx="4" fill="{color}" opacity="0.9"/>'
        )
        parts.append(
            f'<text x="{bar_x + bar_max_w + 10}" y="{y + 15}" class="mono val">'
            f"{cnt} ({pct:.0f}%)</text>"
        )

    # Right Panel: LLM Verification Precision & Hallucinations Dropped across attempts
    parts.append('<rect x="435" y="190" width="385" height="224" rx="8" fill="#0d1117" stroke="#21262d" stroke-width="1"/>')
    parts.append('<text x="453" y="216" class="mono sec">LLM PRECISION &amp; DROPPED HALLUCINATIONS</text>')

    if not attempts:
        parts.append('<text x="627" y="295" text-anchor="middle" class="mono lbl">Static-Only Check Mode</text>')
        parts.append(
            '<text x="627" y="318" text-anchor="middle" class="mono muted">'
            "Zero LLM calls · 100% deterministic diff scan</text>"
        )
        parts.append(
            f'<text x="627" y="346" text-anchor="middle" class="mono muted">'
            f"Run `diff-cite review` to add local Ollama analysis</text>"
        )
    else:
        plot_x = 468
        plot_y = 240
        plot_w = 334
        plot_h = 112

        # Legend
        parts.append('<rect x="453" y="224" width="10" height="8" rx="2" fill="#3fb950"/>')
        parts.append('<text x="467" y="232" class="mono muted">Verified</text>')
        parts.append('<rect x="530" y="224" width="10" height="8" rx="2" fill="#f85149"/>')
        parts.append('<text x="544" y="232" class="mono muted">Dropped</text>')
        parts.append('<circle cx="614" cy="228" r="3.5" fill="#58a6ff"/>')
        parts.append('<text x="622" y="232" class="mono muted">Precision %</text>')

        # Gridlines
        for frac in (0.0, 0.5, 1.0):
            gy = plot_y + plot_h * (1.0 - frac)
            parts.append(
                f'<line x1="{plot_x}" y1="{gy:.1f}" x2="{plot_x + plot_w}" y2="{gy:.1f}" '
                'stroke="#21262d" stroke-width="1"/>'
            )

        max_claims = max(
            1,
            max((a.verification.verified_findings + a.verification.dropped_findings for a in attempts), default=1),
        )
        n_att = len(attempts)
        slot = plot_w / n_att
        bw = min(38.0, slot * 0.44)
        prec_pts: list[str] = []

        for idx, rec in enumerate(attempts):
            v = rec.verification
            cx = plot_x + slot * (idx + 0.5)
            ver_h = (v.verified_findings / max_claims) * (plot_h - 14)
            drp_h = (v.dropped_findings / max_claims) * (plot_h - 14)
            base_y = plot_y + plot_h

            # Stacked bars: verified bottom (green), dropped top (red)
            if v.verified_findings > 0:
                parts.append(
                    f'<rect x="{cx - bw / 2:.1f}" y="{base_y - ver_h:.1f}" width="{bw:.1f}" '
                    f'height="{max(3.0, ver_h):.1f}" rx="3" fill="#3fb950" opacity="0.88"/>'
                )
            if v.dropped_findings > 0:
                parts.append(
                    f'<rect x="{cx - bw / 2:.1f}" y="{base_y - ver_h - drp_h:.1f}" width="{bw:.1f}" '
                    f'height="{max(3.0, drp_h):.1f}" rx="3" fill="#f85149" opacity="0.9"/>'
                )

            top_y = base_y - ver_h - drp_h
            lbl = f"{v.verified_findings}ok/{v.dropped_findings}x"
            parts.append(
                f'<text x="{cx:.1f}" y="{max(plot_y + 10, top_y - 5):.1f}" text-anchor="middle" '
                f'class="mono" font-size="10" fill="#e6edf3">{html.escape(lbl)}</text>'
            )

            py = plot_y + plot_h * (1.0 - max(0.0, min(1.0, v.precision)))
            prec_pts.append(f"{cx:.1f},{py:.1f}")

            parts.append(
                f'<text x="{cx:.1f}" y="{base_y + 16}" text-anchor="middle" class="mono muted">'
                f"Try {rec.attempt} ({v.precision * 100:.0f}%)</text>"
            )
            parts.append(
                f'<text x="{cx:.1f}" y="{base_y + 30}" text-anchor="middle" class="mono" font-size="9" fill="#6e7681">'
                f"{html.escape(rec.mode)}</text>"
            )

        if len(prec_pts) >= 2:
            parts.append(
                f'<polyline fill="none" stroke="#58a6ff" stroke-width="2" points="{" ".join(prec_pts)}"/>'
            )
        for pt in prec_pts:
            px_s, py_s = pt.split(",")
            parts.append(f'<circle cx="{px_s}" cy="{py_s}" r="3.5" fill="#58a6ff" stroke="#0d1117" stroke-width="1"/>')

    # Footer
    parts.append(
        '<text x="40" y="440" class="mono muted">'
        "diff-cite · Zero-dependency local PR reviewer · Every cited line verified verbatim against unified diff hunks"
        "</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_review_markdown(
    files: list[FileDiff],
    static_findings: list[ReviewFinding],
    attempts: list[AttemptRecord],
    best: AttemptRecord | None,
    mode: str = "review",
) -> str:
    """Render GitHub-Flavored Markdown PR audit with 100% verified findings + Audit Appendix."""
    verified_llm = _verified_llm_findings(best)
    all_verified = _sorted_findings([*static_findings, *verified_llm])
    sev = _severity_counts(all_verified)
    grade = compute_grade(static_findings, verified_llm)
    n_files, n_add, n_del = _diff_totals(files)
    dropped_entries = _all_dropped_checks(attempts, best)

    lines: list[str] = [
        f"# diff-cite PR Risk Audit — Grade `{grade}`",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Mode | `{mode}` |",
        f"| Diff Scope | {n_files} file(s) (`+{n_add}` / `-{n_del}`) |",
        f"| Static Findings | {len(static_findings)} |",
        f"| LLM Verified Findings | {len(verified_llm)} |",
        f"| Hallucinations Dropped | {len(dropped_entries)} |",
        f"| Severity Breakdown | HIGH: **{sev['HIGH']}** · MEDIUM: **{sev['MEDIUM']}** · LOW: **{sev['LOW']}** |",
        "",
    ]

    if best is not None and best.verification.summary:
        lines.extend(["## Reviewer Summary", "", best.verification.summary, ""])

    lines.extend(["## Verified Findings (100% Deterministic Grounding)", ""])
    if not all_verified:
        lines.extend(["No verified findings — diff looks clean.", ""])
    else:
        for idx, f in enumerate(all_verified, start=1):
            sev_tag = _norm_sev(f.severity)
            loc = f"`{f.file}:{f.line}`" if f.line > 0 else f"`{f.file}`"
            lines.append(f"### {idx}. [{sev_tag}] `{f.category}` — {loc} *(source: `{f.source}`)*")
            if f.quote:
                lines.append(f"- **Cited Line:** `{f.quote}`")
            lines.append(f"- **Issue:** {f.issue}")
            if f.fix:
                lines.append(f"- **Suggested Fix:** {f.fix}")
            lines.append("")

    if attempts:
        lines.extend(
            [
                "## LLM Verification Loop",
                "",
                "| Attempt | Mode | Model | Verified | Dropped | Precision | Score | Wall (s) | Flags |",
                "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for rec in attempts:
            v = rec.verification
            flags = []
            if rec.critic_used:
                flags.append(f"CRITIC({rec.critic_model or rec.model})")
            if rec.duplicate:
                flags.append("DUP")
            if rec.is_new_best:
                flags.append("BEST")
            if v.passed:
                flags.append("PASS")
            lines.append(
                f"| #{rec.attempt} | `{rec.mode}` | `{rec.model}` | "
                f"{v.verified_findings}/{v.total_findings} | {v.dropped_findings} | "
                f"{v.precision * 100:.1f}% | {v.score:.3f} | {rec.wall_seconds:.1f}s | "
                f"{', '.join(flags) or '-'} |"
            )
        lines.append("")

    lines.extend(["## Audit Appendix: Dropped Hallucinations", ""])
    if not dropped_entries:
        lines.extend(["No unverified or hallucinated LLM claims were encountered.", ""])
    else:
        lines.extend(
            [
                "Every claim below failed deterministic hunk-line verification and was **excluded** from the main report:",
                "",
                "| Attempt | Status | Claimed Location | Claimed Quote | Verifier Diagnostic |",
                "| :---: | :--- | :--- | :--- | :--- |",
            ]
        )
        for att_num, att_mode, chk in dropped_entries:
            f = chk.finding
            loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
            q_safe = (f.quote or "").replace("|", "\\|").replace("\n", " ")
            d_safe = (chk.detail or "").replace("|", "\\|").replace("\n", " ")
            lines.append(f"| #{att_num} (`{att_mode}`) | `{chk.status}` | `{loc}` | `{q_safe}` | {d_safe} |")
        lines.append("")

    return "\n".join(lines)


def render_review_html(
    files: list[FileDiff],
    static_findings: list[ReviewFinding],
    attempts: list[AttemptRecord],
    best: AttemptRecord | None,
    *,
    svg_chart: str,
    mode: str = "review",
) -> str:
    """Render standalone dark-mode HTML PR audit report with embedded SVG and Audit Appendix."""
    verified_llm = _verified_llm_findings(best)
    all_verified = _sorted_findings([*static_findings, *verified_llm])
    sev = _severity_counts(all_verified)
    grade = compute_grade(static_findings, verified_llm)
    n_files, n_add, n_del = _diff_totals(files)
    dropped_entries = _all_dropped_checks(attempts, best)
    grade_color = _GRADE_COLORS.get(grade, "#58a6ff")

    finding_cards: list[str] = []
    if not all_verified:
        finding_cards.append('<p class="muted">No verified findings — diff looks clean.</p>')
    else:
        for f in all_verified:
            sev_tag = _norm_sev(f.severity)
            sev_col = _SEV_COLORS.get(sev_tag, "#58a6ff")
            loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
            quote_html = (
                f'<div class="quote"><code>{html.escape(f.quote)}</code></div>'
                if f.quote
                else ""
            )
            fix_html = (
                f'<p class="fix"><strong>Fix:</strong> {html.escape(f.fix)}</p>'
                if f.fix
                else ""
            )
            finding_cards.append(
                '<div class="card">'
                '<div class="card-head">'
                f'<span class="badge" style="border-color:{sev_col};color:{sev_col}">{html.escape(sev_tag)}</span>'
                f'<span class="badge muted-badge">{html.escape(f.category)}</span>'
                f'<span class="badge src-badge">{html.escape(f.source)}</span>'
                f'<code class="loc">{html.escape(loc)}</code>'
                "</div>"
                f"{quote_html}"
                f'<p class="issue">{html.escape(f.issue)}</p>'
                f"{fix_html}"
                "</div>"
            )

    attempt_rows: list[str] = []
    for rec in attempts:
        v = rec.verification
        flags = []
        if rec.critic_used:
            flags.append("CRITIC")
        if rec.duplicate:
            flags.append("DUP")
        if rec.is_new_best:
            flags.append("BEST")
        if v.passed:
            flags.append("PASS")
        attempt_rows.append(
            "<tr>"
            f"<td>#{rec.attempt}</td>"
            f"<td><code>{html.escape(rec.mode)}</code></td>"
            f"<td><code>{html.escape(rec.model)}</code></td>"
            f"<td>{v.verified_findings}/{v.total_findings}</td>"
            f"<td>{v.dropped_findings}</td>"
            f"<td>{v.precision * 100:.1f}%</td>"
            f"<td>{v.score:.3f}</td>"
            f"<td>{rec.wall_seconds:.1f}s</td>"
            f"<td>{html.escape(', '.join(flags) or '-')}</td>"
            "</tr>"
        )

    attempts_section = ""
    if attempt_rows:
        attempts_section = (
            "<section>"
            "<h2>LLM Verification Loop</h2>"
            "<table><thead><tr>"
            "<th>Try</th><th>Mode</th><th>Model</th><th>Verified</th><th>Dropped</th>"
            "<th>Precision</th><th>Score</th><th>Wall</th><th>Flags</th>"
            "</tr></thead><tbody>"
            + "".join(attempt_rows)
            + "</tbody></table></section>"
        )

    dropped_rows: list[str] = []
    for att_num, att_mode, chk in dropped_entries:
        f = chk.finding
        loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
        dropped_rows.append(
            "<tr>"
            f"<td>#{att_num} <code>{html.escape(att_mode)}</code></td>"
            f'<td><span class="badge" style="border-color:#f85149;color:#f85149">{html.escape(chk.status)}</span></td>'
            f"<td><code>{html.escape(loc)}</code></td>"
            f"<td><code>{html.escape(f.quote or '')}</code></td>"
            f"<td>{html.escape(chk.detail)}</td>"
            "</tr>"
        )

    if dropped_rows:
        appendix_body = (
            "<p class='muted'>Every claim below failed deterministic hunk-line verification and was "
            "<strong>discarded</strong> from the main report:</p>"
            "<table><thead><tr>"
            "<th>Attempt</th><th>Rejection</th><th>Claimed Location</th><th>Claimed Quote</th><th>Diagnostic</th>"
            "</tr></thead><tbody>"
            + "".join(dropped_rows)
            + "</tbody></table>"
        )
    else:
        appendix_body = '<p class="muted">Zero unverified or hallucinated LLM claims encountered.</p>'

    summary_html = ""
    if best is not None and best.verification.summary:
        summary_html = (
            "<section><h2>Reviewer Summary</h2>"
            f'<div class="card"><p class="issue">{html.escape(best.verification.summary)}</p></div>'
            "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>diff-cite PR Risk Audit (Grade {html.escape(grade)})</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 32px 20px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    line-height: 1.55;
  }}
  .wrap {{ max-width: 920px; margin: 0 auto; }}
  header {{
    display: flex; justify-content: space-between; align-items: center; gap: 16px;
    border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px;
  }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: 0.4px; }}
  h2 {{ margin: 28px 0 12px; font-size: 16px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); }}
  .meta {{ color: var(--muted); font-size: 13px; margin-top: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .grade {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 28px; font-weight: 700; padding: 8px 18px; border-radius: 10px;
    background: var(--panel); border: 2px solid {grade_color}; color: {grade_color};
  }}
  .chart-wrap {{ margin: 18px 0 28px; text-align: center; }}
  .chart-wrap svg {{ max-width: 100%; height: auto; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; margin-bottom: 12px;
  }}
  .card-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 10px; }}
  .badge {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
    border: 1px solid var(--border);
  }}
  .muted-badge {{ color: var(--text); background: #21262d; }}
  .src-badge {{ color: var(--accent); border-color: #1f6feb; }}
  .loc {{ font-size: 13px; color: #f0f6fc; font-weight: 600; }}
  .quote {{
    background: #0d1117; border-left: 3px solid var(--accent); padding: 8px 12px;
    border-radius: 4px; margin: 8px 0; overflow-x: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px;
  }}
  .issue {{ margin: 6px 0 0; font-size: 14px; }}
  .fix {{ margin: 8px 0 0; font-size: 13px; color: #7ee787; }}
  .muted {{ color: var(--muted); font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; background: #0d1117; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  footer {{ margin-top: 34px; padding-top: 14px; border-top: 1px solid var(--border); color: var(--muted); font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>diff-cite :: PR Risk Audit</h1>
      <div class="meta">mode={html.escape(mode)} · {n_files} file(s) (+{n_add}/-{n_del}) · HIGH:{sev['HIGH']} MED:{sev['MEDIUM']} LOW:{sev['LOW']} · dropped:{len(dropped_entries)}</div>
    </div>
    <div class="grade">{html.escape(grade)}</div>
  </header>

  <div class="chart-wrap">
    {svg_chart}
  </div>

  {summary_html}

  <section>
    <h2>Verified Findings ({len(all_verified)})</h2>
    {"".join(finding_cards)}
  </section>

  {attempts_section}

  <section>
    <h2>Audit Appendix: Dropped Hallucinations ({len(dropped_entries)})</h2>
    {appendix_body}
  </section>

  <footer>Generated 100% locally by diff-cite — zero cloud uploads, zero unverified line citations.</footer>
</div>
</body>
</html>
"""


def write_all_reports(
    *,
    files: list[FileDiff],
    static_findings: list[ReviewFinding],
    attempts: list[AttemptRecord],
    best: AttemptRecord | None,
    out_dir: Path,
    mode: str = "review",
) -> dict[str, Path | str]:
    """Generate and write review.md, review.html, and chart_review.svg; return receipt + paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    terminal_receipt = render_terminal_receipt(files, static_findings, attempts, best, mode=mode)
    svg_chart = render_review_svg(files, static_findings, attempts, best)
    markdown = render_review_markdown(files, static_findings, attempts, best, mode=mode)
    html_doc = render_review_html(
        files,
        static_findings,
        attempts,
        best,
        svg_chart=svg_chart,
        mode=mode,
    )

    md_path = out_dir / "review.md"
    html_path = out_dir / "review.html"
    svg_path = out_dir / "chart_review.svg"

    md_path.write_text(markdown, encoding="utf-8")
    html_path.write_text(html_doc, encoding="utf-8")
    svg_path.write_text(svg_chart, encoding="utf-8")

    return {
        "terminal_receipt": terminal_receipt,
        "markdown_path": md_path,
        "html_path": html_path,
        "svg_path": svg_path,
    }
