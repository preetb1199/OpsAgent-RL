"""Online (simulator) evaluation with paired seeds and decision-quality metrics.

Decision-quality metrics
------------------------
* return                – shaped shift objective (ship − 3·miss − inbound holding − move cost)
* on_time_rate          – shipped / (shipped + missed) outbound units due within the shift
* regret                – J(rollout planner) − J(policy) on the *same* seed (CRN-paired)
* normalized_score      – (J − J_random) / (J_planner − J_random), per seed
* invalid_rate          – share of decisions whose committed allocation failed validation. Invalid
                          decisions are EXECUTED fail-closed (``invalid_policy``, default stop-work), so
                          the return / normalized score already pays for them (an all-invalid policy
                          scores below ``random``). Its CI is episode-clustered (decisions within an
                          episode are dependent): ``invalid_rate_ci``; the i.i.d. Wilson interval is
                          kept as ``invalid_rate_ci_iid`` for reference only.
* tool_calls/decision, tool_error_rate, format_errors, alert_check_rate (alerts consulted
  when an alert was active)
"""
from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np

from opsagent.eval.stats import bootstrap_ci, clustered_wilson_ci, holm, paired_bootstrap_diff, wilson_ci
from opsagent.policies.heuristics import Policy
from opsagent.sim.scenarios import make_env

log = logging.getLogger(__name__)


def run_episodes(policy: Policy, regime: str, seeds: list[int], horizon: int, record_steps: bool = False
                 ) -> tuple[list[dict], list[dict]]:
    envs = [make_env(regime, s, horizon) for s in seeds]
    acc = [defaultdict(float) for _ in envs]
    steps: list[dict] = []
    while not envs[0].done:
        obs_before = [e.observe() for e in envs]
        decisions = policy.act_batch(envs)
        for i, (e, d) in enumerate(zip(envs, decisions)):
            a = acc[i]
            a["decisions"] += 1
            a["tool_calls"] += d.n_tool_calls
            a["tool_errors"] += d.n_tool_errors
            a["format_errors"] += d.meta.get("format_errors", 0)
            if d.meta.get("alerts_active"):
                a["alert_decisions"] += 1
                a["alert_checked"] += 1 if d.meta.get("alerts_checked") else 0
            res = e.step(d.allocation)  # invalid allocations are executed fail-closed by the env itself
            a["invalid"] += 0 if (d.valid and res.info["valid"]) else 1
            if record_steps:
                steps.append({"policy": policy.name, "regime": regime, "seed": e.seed, "hour": obs_before[i]["hour"],
                              "observation": obs_before[i], "allocation": d.allocation, "valid": d.valid,
                              "reward": res.reward, "missed": res.missed, "messages": d.messages,
                              "thought": d.meta.get("thought", ""), "tools_used": d.tools_used})
    policy.on_episode_end(envs)
    episodes = []
    for e, a in zip(envs, acc):
        due = e.cum["shipped"] + e.cum["missed"]
        episodes.append({
            "policy": policy.name, "regime": regime, "seed": e.seed, "return": float(e.cum["reward"]),
            "shipped": int(e.cum["shipped"]), "missed": int(e.cum["missed"]),
            "on_time_rate": float(e.cum["shipped"] / due) if due else 1.0,
            "inbound_unit_hours": int(e.cum["inbound_unit_hours"]), "moved": int(e.cum["moved"]),
            "decisions": int(a["decisions"]), "invalid": int(a["invalid"]), "tool_calls": int(a["tool_calls"]),
            "tool_errors": int(a["tool_errors"]), "format_errors": int(a["format_errors"]),
            "alert_decisions": int(a["alert_decisions"]), "alert_checked": int(a["alert_checked"]),
        })
    return episodes, steps


def add_reference_metrics(episodes: list[dict], reference: dict[tuple[str, int], dict]) -> None:
    """Attach regret and normalized score using planner/random returns on the same (regime, seed)."""
    for ep in episodes:
        ref = reference.get((ep["regime"], ep["seed"]))
        if not ref:
            continue
        jp, jr = ref["planner"], ref["random"]
        ep["regret"] = jp - ep["return"]
        denom = jp - jr
        ep["normalized_score"] = (ep["return"] - jr) / denom if abs(denom) > 1e-9 else float("nan")


def summarize(episodes: list[dict], n_boot: int = 2000) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for ep in episodes:
        groups[(ep["policy"], ep["regime"])].append(ep)
    rows = []
    for (pol, reg), eps in sorted(groups.items()):
        row = {"policy": pol, "regime": reg, "n_episodes": len(eps)}
        for key in ("return", "on_time_rate", "missed", "regret", "normalized_score", "moved"):
            vals = [e[key] for e in eps if key in e and np.isfinite(e[key])]
            if vals:
                m, lo, hi = bootstrap_ci(vals, n_boot=n_boot)
                row[key] = m
                row[f"{key}_ci"] = [lo, hi]
        dec = sum(e["decisions"] for e in eps)
        inv = sum(e["invalid"] for e in eps)
        p, lo, hi = wilson_ci(inv, dec)
        row["invalid_rate_ci_iid"] = [lo, hi]
        p, lo, hi = clustered_wilson_ci([e["invalid"] for e in eps], [e["decisions"] for e in eps])
        row["invalid_rate"], row["invalid_rate_ci"] = p, [lo, hi]
        row["tool_calls_per_decision"] = sum(e["tool_calls"] for e in eps) / max(1, dec)
        row["tool_error_rate"] = sum(e["tool_errors"] for e in eps) / max(1, sum(e["tool_calls"] for e in eps))
        ad = sum(e["alert_decisions"] for e in eps)
        row["alert_check_rate"] = (sum(e["alert_checked"] for e in eps) / ad) if ad else float("nan")
        rows.append(row)
    return rows


def paired_comparisons(episodes: list[dict], baseline: str, metric: str = "return") -> list[dict]:
    """Paired (same seed) differences of each policy vs ``baseline`` per regime, Holm-adjusted."""
    by = defaultdict(dict)
    for ep in episodes:
        by[(ep["policy"], ep["regime"])][ep["seed"]] = ep[metric]
    out = []
    for (pol, reg), vals in sorted(by.items()):
        if pol == baseline or (baseline, reg) not in by:
            continue
        base = by[(baseline, reg)]
        seeds = sorted(set(vals) & set(base))
        if len(seeds) < 2:
            continue
        res = paired_bootstrap_diff([vals[s] for s in seeds], [base[s] for s in seeds])
        out.append({"policy": pol, "baseline": baseline, "regime": reg, "metric": metric, **res})
    adj = holm([r["p_wilcoxon"] for r in out])
    for r, a in zip(out, adj):
        r["p_holm"] = a
    return out
