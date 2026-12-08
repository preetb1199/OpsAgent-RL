"""Non-LLM policies: OR heuristics, random, and a simulation-based rollout planner.

All policies implement ``act_batch(envs) -> list[Decision]`` so that evaluation can run
many episodes in lock-step (which lets LLM policies batch generation across episodes).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from opsagent.sim.actions import (
    candidate_plans,
    deadline_greedy_plan,
    keep_previous_plan,
    proportional_plan,
    random_plan,
    static_plan,
)
from opsagent.sim.fulfillment import PROCESSES, FulfillmentEnv
from opsagent.utils import derive_seed


@dataclass
class Decision:
    allocation: dict[str, int]
    valid: bool = True
    n_tool_calls: int = 0
    n_tool_errors: int = 0
    tools_used: list[str] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


class Policy:
    name = "policy"

    def act_batch(self, envs: list[FulfillmentEnv]) -> list[Decision]:  # pragma: no cover - interface
        raise NotImplementedError

    def on_episode_end(self, envs: list[FulfillmentEnv]) -> None:
        """Hook for policies with memory (e.g. Reflexion)."""


class FnPolicy(Policy):
    def __init__(self, name: str, fn: Callable[[FulfillmentEnv], dict[str, int]]):
        self.name = name
        self.fn = fn

    def act_batch(self, envs):
        return [Decision(allocation=self.fn(e)) for e in envs]


class RandomPolicy(Policy):
    """Uniform-Dirichlet random staffing; STATELESS per (seed, regime, episode seed, hour).

    The draw for an env is a pure function of ``(self.seed, env.sc.name, env.seed, env.t)``, so the
    same episode yields exactly the same random actions no matter the batch composition, call order
    or whether it was run earlier (e.g. when ``reference.json`` was computed) or later (evaluation).
    The historical implementation shared one advancing RNG stream, so reference and evaluation
    runs of ``random`` differed and its normalized score was not 0 by construction.
    """

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = int(seed)

    def act_batch(self, envs):
        out = []
        for e in envs:
            rng = np.random.default_rng(derive_seed("random_policy", self.seed, e.sc.name, e.seed, e.t))
            out.append(Decision(allocation=random_plan(e, rng)))
        return out


# ------------------------------------------------------------------ action-value estimation
def rollout_return(env: FulfillmentEnv, first_action: dict[str, int] | None,
                   base: Callable[[FulfillmentEnv], dict[str, int]]) -> float:
    """Return-to-go of taking ``first_action`` (if given) then following ``base`` until shift end."""
    total = 0.0
    if first_action is not None and not env.done:
        total += env.step(first_action).reward
    while not env.done:
        total += env.step(base(env)).reward
    return total


def estimate_q(env: FulfillmentEnv, actions: list[dict[str, int]], n_rollouts: int = 2,
               base: Callable[[FulfillmentEnv], dict[str, int]] = deadline_greedy_plan,
               crn_seed: int = 0) -> np.ndarray:
    """Monte Carlo Q(s, a) for each candidate action under a fixed continuation policy.

    Common random numbers: rollout ``m`` reseeds every clone with the same seed, so all
    candidates face identical future demand/absenteeism/noise, and differences in the
    estimates are driven by the actions rather than by sampling noise.
    """
    q = np.zeros(len(actions), dtype=np.float64)
    for m in range(max(1, n_rollouts)):
        seed = (crn_seed * 7_919 + env.seed * 31 + env.t * 1_009 + m) % (2**32)
        for i, a in enumerate(actions):
            sim = env.clone()
            sim.reseed(seed)
            q[i] += rollout_return(sim, a, base)
    return q / max(1, n_rollouts)


class RolloutPlanner(Policy):
    """One-step lookahead rollout algorithm (policy improvement over the base heuristic).

    Uses simulator access, so it is a *reference* planner for decision-regret metrics and
    a teacher for trajectory synthesis — not a deployable baseline under partial information.
    """

    name = "rollout_planner"

    def __init__(self, n_candidates: int = 8, n_rollouts: int = 2,
                 base: Callable[[FulfillmentEnv], dict[str, int]] = deadline_greedy_plan):
        self.k = n_candidates
        self.m = n_rollouts
        self.base = base

    def plan(self, env: FulfillmentEnv) -> tuple[dict[str, int], np.ndarray, list[dict[str, int]]]:
        cands = candidate_plans(env, self.k)
        q = estimate_q(env, cands, self.m, self.base, crn_seed=12345)
        return cands[int(np.argmax(q))], q, cands

    def act_batch(self, envs):
        out = []
        for e in envs:
            a, q, cands = self.plan(e)
            out.append(Decision(allocation=a, meta={"q_best": float(q.max()), "q_spread": float(q.max() - q.min())}))
        return out


HEURISTICS: dict[str, Callable[[FulfillmentEnv], dict[str, int]]] = {
    "static": static_plan,
    "backlog_proportional": proportional_plan,
    "deadline_greedy": deadline_greedy_plan,
    "keep_previous": keep_previous_plan,
}


def make_baseline(name: str, seed: int = 0, planner_cfg: dict | None = None) -> Policy:
    if name == "random":
        return RandomPolicy(seed)
    if name == "rollout_planner":
        cfg = planner_cfg or {}
        return RolloutPlanner(n_candidates=int(cfg.get("n_candidates", 8)), n_rollouts=int(cfg.get("n_rollouts", 2)))
    if name in HEURISTICS:
        return FnPolicy(name, HEURISTICS[name])
    raise ValueError(f"unknown baseline {name!r}")


__all__ = ["Decision", "Policy", "FnPolicy", "RandomPolicy", "RolloutPlanner", "estimate_q", "rollout_return",
           "HEURISTICS", "make_baseline", "PROCESSES"]
