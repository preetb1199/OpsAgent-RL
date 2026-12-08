"""Build ``REPORT.md`` and figures from whatever stage outputs exist in a run directory."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _ci(row, key, nd=3):
    if key not in row:
        return "–"
    lo, hi = row.get(f"{key}_ci", [None, None])
    return f"{_fmt(row[key], nd)} [{_fmt(lo, nd)}, {_fmt(hi, nd)}]"


def build_report(run: str | Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(run)
    fig_dir = run / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# OpsAgent-RL report — `{run.name}`", "",
             "All numbers below are produced by this run. Smoke-config runs use a random tiny model and "
             "exist only to verify the pipeline; their values are not research results.", ""]
    made = []
    summary = _load(run / "eval" / "summary.json")
    if summary:
        lines += ["## Online evaluation (paired seeds; 95% bootstrap CIs)", "",
                  "| policy | regime | normalized score | on-time rate | regret | invalid rate | tool calls/decision |",
                  "|---|---|---|---|---|---|---|"]
        for r in summary:
            lines.append(f"| {r['policy']} | {r['regime']} | {_ci(r, 'normalized_score')} | {_ci(r, 'on_time_rate')} | "
                         f"{_ci(r, 'regret', 0)} | {_fmt(r.get('invalid_rate'))} | "
                         f"{_fmt(r.get('tool_calls_per_decision'), 2)} |")
        lines.append("")
        regimes = sorted({r["regime"] for r in summary})
        pols = list(dict.fromkeys(r["policy"] for r in summary))
        fig, ax = plt.subplots(figsize=(max(6, len(pols) * 0.9), 4))
        w = 0.8 / max(1, len(regimes))
        for j, reg in enumerate(regimes):
            vals = [next((r.get("normalized_score", np.nan) for r in summary if r["policy"] == p and r["regime"] == reg),
                         np.nan) for p in pols]
            ax.bar(np.arange(len(pols)) + j * w, vals, w, label=reg)
        ax.set_xticks(np.arange(len(pols)) + w * (len(regimes) - 1) / 2)
        ax.set_xticklabels(pols, rotation=45, ha="right")
        ax.set_ylabel("normalized score (0=random, 1=planner)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / "normalized_scores.png", dpi=150)
        plt.close(fig)
        made.append("normalized_scores.png")
    paired = _load(run / "eval" / "paired.json")
    if paired:
        lines += ["## Paired differences in return vs baseline (Holm-adjusted Wilcoxon)", "",
                  "| policy | baseline | regime | mean diff [95% CI] | p (Holm) |", "|---|---|---|---|---|"]
        for r in paired:
            lines.append(f"| {r['policy']} | {r['baseline']} | {r['regime']} | {_fmt(r['mean_diff'], 1)} "
                         f"[{_fmt(r['ci_low'], 1)}, {_fmt(r['ci_high'], 1)}] | {_fmt(r.get('p_holm'), 4)} |")
        lines.append("")
    glog = run / "adapters" / "grpo" / "train_log.jsonl"
    if glog.exists():
        recs = [json.loads(x) for x in glog.read_text().splitlines() if x.strip()]
        recs = [r for r in recs if r.get("stage") == "grpo"]
        if recs:
            fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
            ax[0].plot([r["iteration"] for r in recs], [r["reward_mean"] for r in recs])
            ax[0].set_title("GRPO mean step reward")
            ax[1].plot([r["iteration"] for r in recs], [r["valid_rate"] for r in recs])
            ax[1].set_title("valid-action rate")
            for a in ax:
                a.set_xlabel("iteration")
            fig.tight_layout()
            fig.savefig(fig_dir / "grpo_training.png", dpi=150)
            plt.close(fig)
            made.append("grpo_training.png")
            lines += ["## GRPO training", "", f"Iterations: {len(recs)}; first/last mean reward: "
                      f"{_fmt(recs[0]['reward_mean'])} / {_fmt(recs[-1]['reward_mean'])}", ""]
    cont = _load(run / "continual" / "results.json")
    if cont:
        lines += ["## Continual post-training", "", "| strategy | avg final | BWT | forgetting |", "|---|---|---|---|"]
        for k, v in cont.items():
            lines.append(f"| {k} | {_fmt(v.get('avg_final'))} | {_fmt(v.get('bwt'))} | {_fmt(v.get('forgetting'))} |")
        lines.append("")
    refl = _load(run / "reflexion" / "results.json")
    if refl:
        lines += ["## Reflexion (verbal RL) — second-half paired difference in normalized score", "",
                  "| regime | mean diff [95% CI] |", "|---|---|"]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for reg, v in refl.items():
            d = v["second_half_diff"]
            lines.append(f"| {reg} | {_fmt(d['mean_diff'])} [{_fmt(d['ci_low'])}, {_fmt(d['ci_high'])}] |")
            for cond, ys in v["curves"].items():
                ax.plot(range(1, len(ys) + 1), ys, label=f"{reg}:{cond}")
        ax.set_xlabel("episode")
        ax.set_ylabel("normalized score")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / "reflexion_curves.png", dpi=150)
        plt.close(fig)
        made.append("reflexion_curves.png")
        lines.append("")
    ope = _load(run / "ope" / "results.json")
    if ope:
        for reg, v in ope.items():
            lines += [f"## Off-policy evaluation — {reg}", "",
                      "| target | truth | IS | WIS | PDIS | WPDIS | DM | DR | ESS |", "|---|---|---|---|---|---|---|---|---|"]
            for r in v["targets"]:
                lines.append("| " + " | ".join([r["target"], _fmt(r["truth"], 0)] +
                                                [_fmt(r.get(f"est_{e}"), 0) for e in
                                                 ("IS", "WIS", "PDIS", "WPDIS", "DM", "DR")] + [_fmt(r["ess"], 1)]) + " |")
            lines += ["", "Ranking agreement with ground truth (Spearman / top-1): " + ", ".join(
                f"{e}: {_fmt(x['spearman'], 2)}/{x['top1_correct']}" for e, x in v["ranking"].items()), "",
                f"Offline RL (FQI greedy) online return: {_fmt(v['fqi_greedy_online_return'], 0)} vs deadline-greedy "
                f"{_fmt(v['deadline_greedy_online_return'], 0)}", ""]
    judge = _load(run / "judge" / "validation.json")
    if judge:
        lines += ["## LLM-as-a-judge validation against simulator-grounded advantage", "",
                  "| mode | parse rate | Spearman ρ [95% CI] | AUROC (bad decisions) | length-bias slope |",
                  "|---|---|---|---|---|"]
        for mode, r in judge.items():
            sp = r.get("spearman", {})
            lines.append(f"| {mode} | {_fmt(r.get('parse_rate'))} | {_fmt(sp.get('rho'))} [{_fmt(sp.get('ci_low'))}, "
                         f"{_fmt(sp.get('ci_high'))}] | {_fmt(r.get('auroc_bad_decision'))} | "
                         f"{_fmt(r.get('length_bias_slope'))} |")
        lines.append("")
    if made:
        lines += ["## Figures", ""] + [f"![{m}](figures/{m})" for m in made]
    (run / "REPORT.md").write_text("\n".join(lines) + "\n")
    return {"report": str(run / "REPORT.md"), "figures": made}
