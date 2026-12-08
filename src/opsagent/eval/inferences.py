"""Turn measured outputs into conservative, rule-based inference statements.

Rules
* A difference is called "significant" only if the Holm-adjusted paired Wilcoxon p < 0.05 AND the
  95% paired-bootstrap CI excludes zero. Otherwise it is reported as "no reliable difference".
* Every statement quotes its numbers and sample size; nothing is inferred beyond the data.
* Smoke / tiny-model runs are flagged as pipeline checks with no scientific meaning.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from opsagent.eval.stats import holm, paired_bootstrap_diff
from opsagent.sim.scenarios import ID_REGIMES, OOD_REGIMES

BASELINES = {"random", "static", "backlog_proportional", "deadline_greedy", "keep_previous", "rollout_planner"}
PAIRS = [  # (policy, reference, question)
    ("sft", "base_react", "Does SFT on planner tool traces beat the prompted base model?"),
    ("rft", "sft", "Does rejection-sampling fine-tuning improve on SFT?"),
    ("dpo", "sft", "Does DPO improve on SFT?"),
    ("ipo", "sft", "Does IPO improve on SFT?"),
    ("grpo", "sft", "Does GRPO improve on SFT?"),
    ("grpo", "deadline_greedy", "Does the GRPO agent beat the deadline-greedy heuristic?"),
    ("base_react", "base_no_tools", "Do tools help the prompted base model?"),
    ("grpo", "grpo_no_tools", "Do tools help the GRPO agent?"),
    ("base_react", "base_no_sop", "Does SOP retrieval (RAG) help the base model?"),
    ("base_multi_agent", "base_react", "Does multi-agent orchestration beat a single agent?"),
]


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _f(x, nd=3):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def is_smoke(run: Path) -> bool:
    cfg = _load(run / "config.resolved.json") or {}
    return cfg.get("model", {}).get("base", "tiny") == "tiny"


def paired_table(episodes: list[dict], metric: str = "normalized_score") -> list[dict]:
    by = defaultdict(dict)
    for e in episodes:
        if metric in e and np.isfinite(e[metric]):
            by[(e["policy"], e["regime"])][e["seed"]] = e[metric]
    rows = []
    for pol, ref, q in PAIRS:
        for reg in sorted({r for (_, r) in by}):
            a, b = by.get((pol, reg)), by.get((ref, reg))
            if not a or not b:
                continue
            seeds = sorted(set(a) & set(b))
            if len(seeds) < 3:
                continue
            res = paired_bootstrap_diff([a[s] for s in seeds], [b[s] for s in seeds])
            rows.append({"policy": pol, "reference": ref, "question": q, "regime": reg, **res})
    adj = holm([r["p_wilcoxon"] for r in rows])
    for r, p in zip(rows, adj):
        r["p_holm"] = p
        r["significant"] = bool(np.isfinite(p) and p < 0.05 and (r["ci_low"] > 0 or r["ci_high"] < 0))
    return rows


def generate_inferences(run: str | Path) -> dict[str, list[str]]:
    run = Path(run)
    out: dict[str, list[str]] = defaultdict(list)
    if is_smoke(run):
        out["caveats"].append("SMOKE RUN: random tiny model. All numbers verify the pipeline only and must not be "
                              "interpreted as findings.")
    summary = _load(run / "eval" / "summary.json") or []
    episodes = _jsonl(run / "eval" / "episodes.jsonl")
    if summary:
        def mean_over(pol, regs):
            v = [r.get("normalized_score") for r in summary if r["policy"] == pol and r["regime"] in regs]
            v = [x for x in v if x is not None and np.isfinite(x)]
            return float(np.mean(v)) if v else float("nan")

        pols = list(dict.fromkeys(r["policy"] for r in summary))
        llm = [p for p in pols if p not in BASELINES]
        regs = {r["regime"] for r in summary}
        idr, oodr = [r for r in regs if r in ID_REGIMES], [r for r in regs if r in OOD_REGIMES]
        if llm:
            scores = {p: (mean_over(p, idr), mean_over(p, oodr)) for p in llm}
            best = max(llm, key=lambda p: np.nanmean(scores[p]))
            dg = (mean_over("deadline_greedy", idr), mean_over("deadline_greedy", oodr))
            n_ep = summary[0].get("n_episodes")
            out["headline"].append(
                f"Best LLM condition by mean normalized score (0 = random, 1 = rollout planner): {best} "
                f"({_f(scores[best][0])} in-distribution, {_f(scores[best][1])} held-out). Deadline-greedy heuristic: "
                f"{_f(dg[0])} / {_f(dg[1])}. {n_ep} paired episodes per policy x regime.")
            for p in llm:
                i, o = scores[p]
                if np.isfinite(i) and np.isfinite(o):
                    out["generalization"].append(f"{p}: in-distribution {_f(i)} vs held-out {_f(o)} "
                                                 f"(drop {_f(i - o)}).")
            inv = {r["policy"]: [] for r in summary}
            for r in summary:
                inv[r["policy"]].append(r.get("invalid_rate", np.nan))
            for p in llm:
                tc = float(np.nanmean([r.get("tool_calls_per_decision", np.nan) for r in summary if r["policy"] == p]))
                ac = float(np.nanmean([r.get("alert_check_rate", np.nan) for r in summary if r["policy"] == p]))
                out["reliability"].append(f"{p}: invalid-action rate {_f(float(np.nanmean(inv[p])))}, "
                                          f"tool calls/decision {_f(tc, 2)}, alert-check rate {_f(ac, 2)}.")
    if episodes:
        rows = paired_table(episodes)
        by_q = defaultdict(list)
        for r in rows:
            by_q[(r["policy"], r["reference"], r["question"])].append(r)
        for (pol, ref, q), rs in by_q.items():
            up = [r["regime"] for r in rs if r["significant"] and r["mean_diff"] > 0]
            down = [r["regime"] for r in rs if r["significant"] and r["mean_diff"] < 0]
            md = float(np.mean([r["mean_diff"] for r in rs]))
            verdict = ("yes" if up and not down else "no, it is worse" if down and not up else
                       "mixed" if up and down else "no reliable difference")
            out["methods"].append(
                f"{q} {verdict}. {pol} - {ref}: mean paired diff in normalized score {_f(md)} across {len(rs)} regimes; "
                f"significantly higher in {up or 'none'}, lower in {down or 'none'} (Holm-adjusted, n={rs[0]['n']}/regime).")
        out["_paired_rows"] = [json.dumps(r) for r in rows]
    glog = run / "adapters" / "grpo" / "train_log.jsonl"
    recs = [r for r in _jsonl(glog) if r.get("stage") == "grpo"]
    if len(recs) >= 2:
        k = max(1, len(recs) // 5)
        a, b = np.mean([r["reward_mean"] for r in recs[:k]]), np.mean([r["reward_mean"] for r in recs[-k:]])
        out["training"].append(f"GRPO mean step reward moved from {_f(a)} (first {k} iterations) to {_f(b)} "
                               f"(last {k}); valid-action rate {_f(recs[0]['valid_rate'], 2)} -> "
                               f"{_f(recs[-1]['valid_rate'], 2)}. Training reward is not held-out performance.")
    refl = _load(run / "reflexion" / "results.json") or {}
    for reg, v in refl.items():
        d = v["second_half_diff"]
        sig = d["ci_low"] > 0 or d["ci_high"] < 0
        out["memory"].append(f"Reflexion on {reg}: second-half paired diff vs no-memory {_f(d['mean_diff'])} "
                             f"[{_f(d['ci_low'])}, {_f(d['ci_high'])}], n={d['n']} - "
                             f"{'CI excludes zero' if sig else 'no reliable effect'}.")
    cont = _load(run / "continual" / "results.json") or {}
    if cont:
        parts = [f"{k}: avg final {_f(v.get('avg_final'))}, forgetting {_f(v.get('forgetting'))}"
                 for k, v in cont.items()]
        out["continual"].append("Continual post-training - " + "; ".join(parts)
                                + ". Small eval sets: treat as indicative.")
    ope = _load(run / "ope" / "results.json") or {}
    for reg, v in ope.items():
        errs = defaultdict(list)
        for t in v["targets"]:
            for e in ("IS", "WIS", "PDIS", "WPDIS", "DM", "DR"):
                if f"abs_err_{e}" in t:
                    errs[e].append(t[f"abs_err_{e}"])
        if errs:
            best = min(errs, key=lambda e: np.mean(errs[e]))
            rank = v["ranking"]
            out["ope"].append(f"OPE on {reg}: lowest mean absolute error = {best} ({_f(float(np.mean(errs[best])), 0)}); "
                              f"rank correlation with ground truth: " +
                              ", ".join(f"{e} {_f(x['spearman'], 2)}" for e, x in rank.items()) + ".")
        diff = v["fqi_greedy_online_return"] - v["deadline_greedy_online_return"]
        out["ope"].append(f"Offline RL (FQI) on {reg}: online return {_f(v['fqi_greedy_online_return'], 0)} vs "
                          f"deadline-greedy {_f(v['deadline_greedy_online_return'], 0)} (diff {_f(diff, 0)}).")
    judge = _load(run / "judge" / "validation.json") or {}
    if judge:
        parts = []
        for mode, r in judge.items():
            sp = r.get("spearman", {})
            parts.append(f"{mode}: Spearman {_f(sp.get('rho'))} [{_f(sp.get('ci_low'))}, {_f(sp.get('ci_high'))}], "
                         f"AUROC {_f(r.get('auroc_bad_decision'))}, length-bias slope {_f(r.get('length_bias_slope'))}")
        out["judge"].append("LLM-as-a-judge vs simulator advantage - " + "; ".join(parts) + ".")
    out["caveats"] += [
        "Stylized simulator; results describe method behaviour under controlled deadlines and disruptions, not a real facility.",
        "Rewards and regret use a heuristic-continuation rollout estimate, not the optimal value function.",
        "Significance uses paired seeds with Holm correction within each analysis family; "
        "regimes are not independent replicates of a population.",
    ]
    return dict(out)
