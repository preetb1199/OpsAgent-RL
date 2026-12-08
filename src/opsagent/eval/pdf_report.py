"""Build FINAL_REPORT.pdf: setup, stage status, inferences, result tables and figures, caveats, appendix."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from opsagent.eval.inferences import generate_inferences, is_smoke
from opsagent.eval.report import build_report

SECTION_TITLES = [
    ("headline", "Headline"), ("methods", "Training methods and ablations (paired, Holm-adjusted)"),
    ("generalization", "In-distribution vs held-out regimes"), ("reliability", "Agent reliability"),
    ("training", "Training dynamics"), ("memory", "Memory (Reflexion)"), ("continual", "Continual post-training"),
    ("ope", "Off-policy evaluation and offline RL"), ("judge", "LLM-as-a-judge validation"),
    ("caveats", "Caveats and threats to validity"),
]


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _f(x, nd=3):
    try:
        return "–" if x is None or not np.isfinite(float(x)) else f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def build_pdf(run: str | Path, out_path: str | Path | None = None) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    run = Path(run)
    build_report(run)  # regenerates markdown + figures
    out_path = Path(out_path or run / "FINAL_REPORT.pdf")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=7, leading=9)
    h1, h2 = ss["Heading1"], ss["Heading2"]
    story: list = []

    def P(text, st=body):
        return Paragraph(str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), st)

    def table(header, rows, widths=None):
        data = [[P(h, small) for h in header]] + [[P(c, small) for c in r] for r in rows]
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde4ee")),
                               ("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.extend([t, Spacer(1, 8)])

    cfg = _load(run / "config.resolved.json") or {}
    env = _load(run / "environment.json") or {}
    status = _load(run / "status.json") or {}
    story.append(Paragraph("OpsAgent-RL: Post-Training Tool-Using LLM Agents for Fulfillment Operations", ss["Title"]))
    story.append(P(f"Run: {run.name} | generated {time.strftime('%Y-%m-%d %H:%M')} | model: "
                   f"{cfg.get('model', {}).get('base')} | horizon {cfg.get('sim', {}).get('horizon')} | "
                   f"hardware: {env.get('gpu') or ('CUDA' if env.get('cuda') else 'CPU/MPS')} | torch {env.get('torch')} | "
                   f"transformers {env.get('transformers')} | git {env.get('git_commit') or 'n/a'}"))
    if is_smoke(run):
        story.append(P("WARNING: smoke run with a random tiny model - pipeline verification only, no scientific meaning."))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Stage status", h2))
    rows = []
    for st, v in status.items():
        note = v.get("error", "") if not v.get("ok") else ", ".join(
            f"{k}={json.dumps(val)[:60]}" for k, val in list((v.get("result") or {}).items())[:3])
        rows.append([st, "OK" if v.get("ok") else "FAILED", _f(v.get("seconds"), 0), note[:220]])
    table(["stage", "status", "sec", "result / error"], rows, [1.1 * inch, 0.6 * inch, 0.5 * inch, 5.0 * inch])

    inf = generate_inferences(run)
    story.append(Paragraph("Findings (rule-based; every claim is backed by the tables below)", h1))
    for key, title in SECTION_TITLES:
        if inf.get(key):
            story.append(Paragraph(title, h2))
            for s in inf[key]:
                story.append(P("• " + s))
    story.append(PageBreak())

    summary = _load(run / "eval" / "summary.json")
    if summary:
        story.append(Paragraph("Online evaluation (paired seeds, 95% bootstrap CIs)", h1))
        table(["policy", "regime", "norm. score [CI]", "on-time [CI]", "regret", "invalid", "tools/dec", "alert chk"],
              [[r["policy"], r["regime"],
                f"{_f(r.get('normalized_score'))} [{_f((r.get('normalized_score_ci') or [None])[0])}, "
                f"{_f((r.get('normalized_score_ci') or [None, None])[1])}]",
                f"{_f(r.get('on_time_rate'))} [{_f((r.get('on_time_rate_ci') or [None])[0])}, "
                f"{_f((r.get('on_time_rate_ci') or [None, None])[1])}]",
                _f(r.get("regret"), 0), _f(r.get("invalid_rate")), _f(r.get("tool_calls_per_decision"), 2),
                _f(r.get("alert_check_rate"), 2)] for r in summary],
              [1.2 * inch, 1.1 * inch, 1.3 * inch, 1.2 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch])
    pr = [json.loads(x) for x in inf.get("_paired_rows", [])]
    if pr:
        story.append(Paragraph("Paired comparisons (normalized score; Holm-adjusted Wilcoxon)", h2))
        table(["policy - reference", "regime", "mean diff [95% CI]", "p (Holm)", "sig."],
              [[f"{r['policy']} - {r['reference']}", r["regime"],
                f"{_f(r['mean_diff'])} [{_f(r['ci_low'])}, {_f(r['ci_high'])}]", _f(r.get("p_holm"), 4),
                "yes" if r["significant"] else "no"] for r in pr],
              [2.0 * inch, 1.3 * inch, 1.8 * inch, 0.8 * inch, 0.5 * inch])
    for fig, cap in (("normalized_scores.png", "Normalized score by policy and regime"),
                     ("grpo_training.png", "GRPO training curves"), ("reflexion_curves.png", "Reflexion learning curves")):
        p = run / "figures" / fig
        if p.exists():
            story.append(Paragraph(cap, h2))
            story.append(Image(str(p), width=6.5 * inch, height=3.2 * inch, kind="proportional"))
    cont = _load(run / "continual" / "results.json")
    if cont:
        story.append(Paragraph("Continual post-training: score matrix R[i][j] (after stage i, on regime j)", h2))
        for k, v in cont.items():
            story.append(P(f"{k}: stages {v.get('stages')}; avg final {_f(v.get('avg_final'))}; BWT {_f(v.get('bwt'))}; "
                           f"forgetting {_f(v.get('forgetting'))}; R = {np.round(np.array(v['matrix']), 3).tolist()}"))
    ope = _load(run / "ope" / "results.json")
    if ope:
        for reg, v in ope.items():
            story.append(Paragraph(f"Off-policy evaluation - {reg}", h2))
            table(["target", "truth", "IS", "WIS", "PDIS", "WPDIS", "DM", "DR", "ESS"],
                  [[t["target"], _f(t["truth"], 0)] + [_f(t.get(f"est_{e}"), 0) for e in
                                                       ("IS", "WIS", "PDIS", "WPDIS", "DM", "DR")] + [_f(t["ess"], 1)]
                   for t in v["targets"]])
    judge = _load(run / "judge" / "validation.json")
    if judge:
        story.append(Paragraph("LLM-as-a-judge validation", h2))
        table(["mode", "parse rate", "Spearman [CI]", "AUROC bad", "length slope", "n"],
              [[m, _f(r.get("parse_rate")), f"{_f(r.get('spearman', {}).get('rho'))} "
                f"[{_f(r.get('spearman', {}).get('ci_low'))}, {_f(r.get('spearman', {}).get('ci_high'))}]",
                _f(r.get("auroc_bad_decision")), _f(r.get("length_bias_slope")), r.get("n_parsed")]
               for m, r in judge.items()])
    story.append(PageBreak())
    story.append(Paragraph("Appendix: method summary", h1))
    for line in [
        "Environment: hour-by-hour labor allocation across receive/stow/pick/pack/ship with CPT deadlines (3x miss "
        "penalty), switching costs, partial observability and alerts; ID regimes normal/peak/carrier_disruption/"
        "labor_shortage, held-out pack_outage/peak_plus_outage; common random numbers across policies.",
        "Agent: ReAct JSON protocol, allow-listed read-only tools (CPT status, forecast, rates, alerts, what-if, SOP RAG).",
        "Training: LoRA SFT on planner tool traces; rejection-sampling FT; DPO/IPO on on-policy best-vs-worst pairs; "
        "GRPO with simulator-verified paired-advantage rewards and KL to the SFT reference.",
        "Metrics: normalized score (0=random, 1=rollout planner), regret, on-time rate, invalid-action rate, tool use; "
        "bootstrap CIs, paired Wilcoxon with Holm correction.",
    ]:
        story.append(P(line))
    story.append(Paragraph("Appendix: resolved configuration", h2))
    story.append(P(json.dumps(cfg)[:6000], small))
    story.append(Paragraph("Appendix: environment", h2))
    story.append(P(json.dumps(env), small))
    failed = {k: v for k, v in status.items() if not v.get("ok")}
    if failed:
        story.append(Paragraph("Appendix: failed stages (tracebacks)", h2))
        for k, v in failed.items():
            story.append(P(f"{k}: {v.get('traceback', v.get('error', ''))[-1500:]}", small))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(out_path), pagesize=letter, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                      topMargin=0.6 * inch, bottomMargin=0.6 * inch, title="OpsAgent-RL results").build(story)
    md = run / "REPORT.md"
    if md.exists():
        extra = ["", "## Findings (rule-based)", ""]
        for key, title in SECTION_TITLES:
            if inf.get(key):
                extra += [f"### {title}"] + [f"- {s}" for s in inf[key]] + [""]
        md.write_text(md.read_text() + "\n".join(extra) + "\n")
    return out_path
