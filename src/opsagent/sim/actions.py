"""Allocation validation, OR-style heuristic plans and the candidate-plan library.

The candidate library provides a small discrete action set per state. It is used by
the behaviour policy for logged data, by off-policy evaluation, by fitted-Q iteration,
by the rollout planner, and to read out an LLM's distribution over plans.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from opsagent.sim.fulfillment import INBOUND, NOMINAL_RATES, OUTBOUND, PROCESSES

if TYPE_CHECKING:  # pragma: no cover
    from opsagent.sim.fulfillment import FulfillmentEnv


def largest_remainder(weights: Mapping[str, float], total: int) -> dict[str, int]:
    """Integer apportionment of ``total`` workers proportional to non-negative weights."""
    w = {p: max(0.0, float(weights.get(p, 0.0))) for p in PROCESSES}
    s = sum(w.values())
    if total <= 0:
        return {p: 0 for p in PROCESSES}
    if s <= 0:
        w = {p: 1.0 for p in PROCESSES}
        s = float(len(PROCESSES))
    raw = {p: total * w[p] / s for p in PROCESSES}
    base = {p: int(math.floor(raw[p])) for p in PROCESSES}
    rem = total - sum(base.values())
    order = sorted(PROCESSES, key=lambda p: (raw[p] - base[p], w[p]), reverse=True)
    for p in order[:rem]:
        base[p] += 1
    return base


def scale_to_headcount(alloc: Mapping[str, int], headcount: int) -> dict[str, int]:
    tot = sum(int(alloc.get(p, 0)) for p in PROCESSES)
    if tot <= headcount:
        return {p: int(alloc.get(p, 0)) for p in PROCESSES}
    return largest_remainder({p: float(alloc.get(p, 0)) for p in PROCESSES}, headcount)


def validate_allocation(raw: Any, headcount: int, fallback: Mapping[str, int] | None = None
                        ) -> tuple[dict[str, int], bool, str]:
    """Validate a proposed allocation.

    Returns ``(allocation, is_valid, reason)``. Invalid proposals are replaced by
    ``fallback`` so the episode can continue; the invalid flag is recorded and penalised.

    Callers MUST pass a *fail-closed* fallback (``fail_closed_allocation``): the historical
    fallback was the previous allocation, so a model that never produced valid JSON simply
    "kept the previous staffing" and earned the heuristic's reward (silent reward hacking).
    With ``fallback=None`` the replacement is the all-zero (stop-work) allocation.
    """
    fb = scale_to_headcount(fallback or {p: 0 for p in PROCESSES}, headcount)
    if not isinstance(raw, Mapping):
        return fb, False, "allocation is not an object"
    norm = {str(k).strip().lower(): v for k, v in raw.items()}
    unknown = [k for k in norm if k not in PROCESSES]
    if unknown:
        return fb, False, f"unknown processes: {unknown}"
    out: dict[str, int] = {}
    for p in PROCESSES:
        v = norm.get(p, 0)
        if isinstance(v, bool):
            return fb, False, f"non-numeric value for {p}"
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return fb, False, f"non-numeric value for {p}"
        if not math.isfinite(fv) or fv < 0:
            return fb, False, f"negative or non-finite value for {p}"
        out[p] = int(round(fv))
    if sum(out.values()) > headcount:
        return fb, False, f"allocation total {sum(out.values())} exceeds headcount {headcount}"
    return out, True, "ok"


INVALID_POLICIES: tuple[str, ...] = ("zero", "keep_previous")


def fail_closed_allocation(env: FulfillmentEnv, policy: str = "zero") -> dict[str, int]:
    """Allocation executed when the decision-maker emitted an invalid / missing allocation.

    * ``zero`` (default, fail closed): nobody is staffed this hour. Nothing ships, queues age and
      CPT cut-offs are missed, so an invalid output is strictly unattractive compared with any
      competent valid allocation. No labour is moved (no move penalty is incurred).
    * ``keep_previous`` (LEGACY, reward-hackable): repeat the previous allocation.

    Whatever the policy, training rewards additionally cap an invalid decision's reward at the
    worst valid reference action (``opsagent.rl.rollouts.score_decisions``).
    """
    if policy == "zero":
        return {p: 0 for p in PROCESSES}
    if policy == "keep_previous":
        return keep_previous_plan(env)
    raise ValueError(f"unknown invalid_policy {policy!r}; expected one of {INVALID_POLICIES}")


def safety_floor_plans(env: FulfillmentEnv, k: int = 8) -> list[dict[str, int]]:
    """Valid reference actions used to bound the reward of invalid output from above.

    Candidate library + stop-work + 'everyone on a single process' extremes (the only structurally
    degenerate valid allocations). The reward of an invalid decision is capped at the minimum over
    this set (and over the valid decisions in the same group).
    """
    out = [fail_closed_allocation(env, "zero")] + candidate_plans(env, k)
    for p in PROCESSES:
        out.append({q: (env.headcount if q == p else 0) for q in PROCESSES})
    return out


# ---------------------------------------------------------------------- heuristics
def proportional_plan(env: FulfillmentEnv) -> dict[str, int]:
    """Staff proportional to current queue workload (worker-hours needed)."""
    obs = env.observe()["queues"]
    rates = env.current_rates()
    need = {p: obs[p] / max(1e-6, rates[p]) for p in PROCESSES}
    return largest_remainder(need, env.headcount)


def static_plan(env: FulfillmentEnv) -> dict[str, int]:
    base = env.default_allocation()
    return scale_to_headcount(base, env.headcount) if sum(base.values()) > env.headcount else \
        largest_remainder({p: float(v) for p, v in base.items()}, env.headcount)


def deadline_greedy_plan(env: FulfillmentEnv) -> dict[str, int]:
    """Deadline-aware greedy: staff outbound stages to clear work for upcoming CPTs.

    For each outbound stage the required rate is the max over upcoming CPTs of
    (cumulative units of that stage and upstream stages due by the CPT) / hours left,
    accounting for pipeline depth. Remaining headcount covers inbound workload.
    """
    rates = env.current_rates()
    H = env.headcount
    upcoming = sorted([k for k in range(len(env.cpts)) if env.cpts[k] > env.t], key=lambda k: env.cpts[k])
    need = {p: 0.0 for p in PROCESSES}
    depth = {"pick": 2, "pack": 1, "ship": 0}  # stages remaining after this one
    for p in OUTBOUND:
        best = 0.0
        cum = 0.0
        for k in upcoming:
            if p == "pick":
                units = env.pick_q[k]
            elif p == "pack":
                units = env.pick_q[k] + env.pack_q[k]
            else:
                units = env.pick_q[k] + env.pack_q[k] + env.ship_q[k]
            cum += units
            hours = max(1, env.cpts[k] - env.t - depth[p])
            best = max(best, cum / hours)
        need[p] = best / max(1e-6, rates[p])
    out_need = sum(need[p] for p in OUTBOUND)
    if out_need >= H:
        alloc = largest_remainder({p: need[p] for p in OUTBOUND}, H)
        return alloc
    out_alloc = {p: int(math.ceil(need[p])) for p in OUTBOUND}
    while sum(out_alloc.values()) > H:
        q = max(OUTBOUND, key=lambda p: out_alloc[p] - need[p])
        out_alloc[q] -= 1
    rem = H - sum(out_alloc.values())
    in_need = {"receive": env.receive_q / max(1e-6, rates["receive"]),
               "stow": env.stow_q / max(1e-6, rates["stow"])}
    if sum(in_need.values()) <= 0:
        in_need = {"receive": 1.0, "stow": 1.0}
    tot = sum(in_need.values())
    n_recv = int(round(rem * in_need["receive"] / tot))
    alloc = dict(out_alloc)
    alloc["receive"] = n_recv
    alloc["stow"] = rem - n_recv
    return {p: int(alloc[p]) for p in PROCESSES}


def keep_previous_plan(env: FulfillmentEnv) -> dict[str, int]:
    return scale_to_headcount(env.prev_alloc, env.headcount)


def shift_workers(alloc: Mapping[str, int], src: tuple[str, ...], dst: str, n: int) -> dict[str, int]:
    out = dict(alloc)
    for _ in range(max(0, n)):
        donors = [p for p in src if out[p] > 0 and p != dst]
        if not donors:
            break
        d = max(donors, key=lambda p: out[p])
        out[d] -= 1
        out[dst] += 1
    return out


def random_plan(env: FulfillmentEnv, rng: np.random.Generator) -> dict[str, int]:
    w = rng.dirichlet(np.ones(len(PROCESSES)))
    return largest_remainder(dict(zip(PROCESSES, w)), env.headcount)


def candidate_plans(env: FulfillmentEnv, k: int = 8) -> list[dict[str, int]]:
    """Deterministic library of ``k`` distinct candidate allocations for the current state."""
    rng = np.random.default_rng((env.seed * 1_000_003 + env.t * 97 + 11) % (2**32))
    dg = deadline_greedy_plan(env)
    pr = proportional_plan(env)
    base = [
        dg,
        pr,
        keep_previous_plan(env),
        static_plan(env),
        shift_workers(dg, INBOUND, "pack", max(1, env.headcount // 10)),
        shift_workers(dg, INBOUND, "pick", max(1, env.headcount // 10)),
        shift_workers(dg, OUTBOUND, "stow", max(1, env.headcount // 10)),
        shift_workers(dg, ("pick",), "ship", max(1, env.headcount // 20)),
    ]
    out: list[dict[str, int]] = []
    seen: set[tuple[int, ...]] = set()
    for plan in base:
        key = tuple(plan[p] for p in PROCESSES)
        if key not in seen:
            seen.add(key)
            out.append(plan)
        if len(out) >= k:
            return out
    tries = 0
    while len(out) < k and tries < 200:
        tries += 1
        plan = dict(dg)
        for _ in range(int(rng.integers(1, 4))):
            src, dst = rng.choice(len(PROCESSES), size=2, replace=False)
            if plan[PROCESSES[src]] > 0:
                plan[PROCESSES[src]] -= 1
                plan[PROCESSES[dst]] += 1
        key = tuple(plan[p] for p in PROCESSES)
        if key not in seen:
            seen.add(key)
            out.append(plan)
    return out


def l1(a: Mapping[str, int], b: Mapping[str, int]) -> int:
    return int(sum(abs(int(a[p]) - int(b[p])) for p in PROCESSES))


__all__ = [
    "largest_remainder", "scale_to_headcount", "validate_allocation", "proportional_plan", "static_plan",
    "deadline_greedy_plan", "keep_previous_plan", "shift_workers", "random_plan", "candidate_plans", "l1",
    "NOMINAL_RATES", "INVALID_POLICIES", "fail_closed_allocation", "safety_floor_plans",
]
