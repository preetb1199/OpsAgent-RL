"""LLM-as-a-judge for agent decision quality, validated against simulator ground truth.

Scaling evaluation to many agent decisions (or to settings without a simulator) needs a
judge. We measure how well a rubric-based judge recovers *simulator-grounded* decision
quality: the CRN-paired advantage A(s, a) = Q(s, a) - Q(s, a_planner).

Judge modes
* ``rationale_only`` – sees the agent's stated reasoning and action only.
* ``grounded``       – additionally sees the state and the tool results the agent saw.

Validation metrics: Spearman correlation between judge score and advantage (bootstrap CI),
AUROC for flagging bad decisions (A < -delta), and a rationale-length bias slope (OLS of
score on log rationale length, controlling for advantage).
"""
from __future__ import annotations

import json
import re

import numpy as np

from opsagent.eval.stats import auroc, spearman_with_ci
from opsagent.sim.fulfillment import OUTBOUND, PROCESSES

JUDGE_SYSTEM = """You are an expert fulfillment-center operations manager grading one hourly labor-allocation \
decision made by an AI agent. Score DECISION QUALITY from 1 (harmful) to 5 (excellent) using this rubric:
- Deadline protection: staffing matches outbound work due at the nearest carrier pull times (CPTs).
- Pipeline balance: no outbound stage starves or floods the next.
- Use of information: alerts (CPT changes, outages) and backlog are reflected in the action.
- Stability: labor moves are justified; inbound backlog is not neglected without reason.
Return ONLY a JSON object: {"score": <1-5 integer>, "issues": ["<short issue>", ...]}"""


def judge_prompt(step: dict, mode: str) -> list[dict]:
    parts = []
    if mode == "grounded":
        parts.append("State: " + json.dumps(step["observation"], separators=(",", ":")))
        tool_lines = [m["content"] for m in step.get("messages", []) if m["role"] == "user"
                      and m["content"].startswith("TOOL_RESULT")]
        if tool_lines:
            parts.append("Tool results seen by the agent:\n" + "\n".join(tool_lines))
    parts.append("Agent reasoning: " + (step.get("thought") or "(none)"))
    parts.append("Committed allocation: " + json.dumps(step["allocation"]))
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": "\n".join(parts)}]


def parse_score(text: str) -> float | None:
    m = re.search(r'"score"\s*:\s*([1-5])', text or "")
    if m:
        return float(m.group(1))
    m = re.search(r"\b([1-5])\b", text or "")
    return float(m.group(1)) if m else None


def heuristic_judge_score(step: dict, mode: str) -> float:
    """Offline stand-in judge (smoke tests): rewards outbound share when backlog is high."""
    obs = step["observation"]
    q = obs["queues"]
    a = step["allocation"]
    total = max(1, sum(a.values()))
    out_share = sum(a[p] for p in OUTBOUND) / total
    out_load = (q["pick"] + q["pack"] + q["ship"]) / max(1, sum(q.values()))
    score = 5 - 6 * abs(out_share - out_load)
    if mode == "rationale_only":
        score = 3 + 0.002 * len(step.get("thought", ""))  # deliberately crude: length-biased
    return float(np.clip(round(score), 1, 5))


class Judge:
    def __init__(self, backend=None, mode: str = "grounded", temperature: float = 0.0):
        self.backend = backend
        self.mode = mode
        self.temperature = temperature

    def score(self, steps: list[dict]) -> list[float | None]:
        if self.backend is None:
            return [heuristic_judge_score(s, self.mode) for s in steps]
        convs = [judge_prompt(s, self.mode) for s in steps]
        ctxs = [{"task": "judge", "fallback_text": json.dumps({"score": heuristic_judge_score(s, self.mode)})}
                for s in steps]
        texts = self.backend.generate_batch(convs, temperature=self.temperature, max_new_tokens=80, contexts=ctxs)
        return [parse_score(t) for t in texts]


def validate_judge(steps: list[dict], scores: list[float | None], bad_delta: float = 50.0) -> dict:
    """Agreement between judge scores and simulator-grounded advantages (``step['advantage']``)."""
    pairs = [(s["advantage"], sc, len(s.get("thought", "")) + 1) for s, sc in zip(steps, scores) if sc is not None]
    out = {"n_steps": len(steps), "n_parsed": len(pairs), "parse_rate": len(pairs) / max(1, len(steps))}
    if len(pairs) < 3:
        return out
    adv = np.array([p[0] for p in pairs], dtype=float)
    sc = np.array([p[1] for p in pairs], dtype=float)
    ln = np.log(np.array([p[2] for p in pairs], dtype=float))
    out["spearman"] = spearman_with_ci(sc, adv)
    out["auroc_bad_decision"] = auroc(-sc, (adv < -bad_delta).astype(int))
    out["bad_decision_rate"] = float(np.mean(adv < -bad_delta))
    X = np.column_stack([np.ones_like(adv), (adv - adv.mean()) / (adv.std() + 1e-9), ln - ln.mean()])
    if np.linalg.matrix_rank(X) == X.shape[1]:
        coef, *_ = np.linalg.lstsq(X, sc, rcond=None)
        out["length_bias_slope"] = float(coef[2])
    out["score_hist"] = {str(k): int((sc == k).sum()) for k in range(1, 6)}
    return out


__all__ = ["Judge", "JUDGE_SYSTEM", "judge_prompt", "parse_score", "validate_judge", "PROCESSES"]
