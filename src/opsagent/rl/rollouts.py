"""Sampling and simulator-grounded scoring shared by RFT, DPO pair mining and GRPO.

What this is (and is not)
-------------------------
Every training example is ONE decision hour at a *state sampled by a noisy deadline-greedy
heuristic* (``sample_states``, i.e. off-policy states, not states visited by the LLM). The LLM
emits one allocation for that state, which is scored by a Monte-Carlo return with a heuristic
continuation. Downstream GRPO therefore optimises a ONE-STEP CONTEXTUAL BANDIT; it is not
multi-turn / sequential RL (the policy's own later states are never visited or credited).
"multi-turn" here only means the tool-call dialogue *within* a single hour's decision.

Verifiable step reward
----------------------
For a decision state s and a committed allocation a, the reward is the CRN-paired
advantage over the base heuristic:

    r(s, a) = [Q^base(s, a_exec) - Q^base(s, a_base)] / reward_scale
              - invalid_penalty * 1[a invalid]  - tool_cost * max(0, #calls - free_calls)

where ``a_exec`` is what the simulator actually executes: the committed allocation if it is valid,
otherwise the FAIL-CLOSED allocation (``invalid_policy``; default stop-work). In addition the
reward of an invalid decision is capped at the worst valid reference action (candidate library,
stop-work, single-process extremes) and at the worst valid decision of its own group, so an
invalid output can never out-score a valid one (previously it silently executed the previous
allocation and could earn the full heuristic reward).

where Q^base(s, a) is the Monte Carlo return of taking a and then following the
deadline-greedy heuristic to the end of the shift, averaged over ``n_rollouts`` common-
random-number futures. Using the same futures for every candidate and for a_base removes
most demand noise from the comparison (variance reduction), and the base-policy
continuation makes this a one-step policy-improvement signal (rollout algorithm).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from opsagent.policies.agent import AgentPolicy
from opsagent.policies.heuristics import Decision, estimate_q
from opsagent.sim.actions import (
    INVALID_POLICIES,
    candidate_plans,
    deadline_greedy_plan,
    fail_closed_allocation,
    safety_floor_plans,
)
from opsagent.sim.fulfillment import FulfillmentEnv
from opsagent.sim.scenarios import make_env, regime_seed
from opsagent.utils import derive_seed


@dataclass
class ScoringConfig:
    n_rollouts: int = 2
    reward_scale: float = 100.0
    invalid_penalty: float = 2.0
    tool_cost: float = 0.05
    free_tool_calls: int = 2
    crn_seed: int = 777
    invalid_policy: str = "zero"  # executed for invalid output: "zero" (fail closed) | "keep_previous" (legacy)
    floor_candidates: int = 8  # size of the candidate library that bounds invalid rewards from above

    @classmethod
    def from_dict(cls, d: dict | None) -> ScoringConfig:
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class GroupSample:
    state_id: int
    regime: str
    seed: int
    hour: int
    decisions: list[Decision]
    q: np.ndarray
    q_base: float
    rewards: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def valid(self) -> np.ndarray:
        return np.array([d.valid for d in self.decisions], dtype=bool)


def sample_states(regimes: list[str], n: int, horizon: int, base_seed: int, explore: float = 0.3
                  ) -> list[FulfillmentEnv]:
    """Decision states visited by a noisy deadline-greedy behaviour policy across regimes.

    These are OFF-POLICY states (the LLM never visits them by acting); ``base_seed`` must come from
    ``opsagent.utils.stage_seed`` so that stages / iterations never replay each other's episodes.
    """
    rng = np.random.default_rng(derive_seed("sample_states", base_seed))
    states = []
    for i in range(n):
        regime = regimes[i % len(regimes)]
        env = make_env(regime, regime_seed(regime, base_seed, i), horizon)
        k = int(rng.integers(0, horizon))
        for _ in range(k):
            if rng.random() < explore:
                cands = candidate_plans(env, 8)
                a = cands[int(rng.integers(len(cands)))]
            else:
                a = deadline_greedy_plan(env)
            env.step(a)
        states.append(env.clone())
    return states


def score_decisions(env: FulfillmentEnv, decisions: list[Decision], cfg: ScoringConfig
                    ) -> tuple[np.ndarray, float, np.ndarray]:
    """Return ``(q, q_base, rewards)``; ``q`` is the return of the action actually *executed*.

    Invalid decisions are executed with the fail-closed allocation (never the model's raw output,
    never the previous allocation unless ``invalid_policy='keep_previous'``) and their reward is
    capped at ``min(worst valid reference action, worst valid decision in the group) - invalid_penalty``.
    """
    if cfg.invalid_policy not in INVALID_POLICIES:
        raise ValueError(f"unknown invalid_policy {cfg.invalid_policy!r}")
    safe = fail_closed_allocation(env, cfg.invalid_policy)
    exec_allocs = [d.allocation if d.valid else safe for d in decisions]
    any_invalid = any(not d.valid for d in decisions)
    floor_allocs = safety_floor_plans(env, cfg.floor_candidates) if any_invalid else []
    q_all = estimate_q(env, exec_allocs + [deadline_greedy_plan(env)] + floor_allocs, cfg.n_rollouts, crn_seed=cfg.crn_seed)
    n = len(decisions)
    q, q_base = q_all[:n], float(q_all[n])
    adv = (q - q_base) / cfg.reward_scale
    invalid = np.array([0.0 if d.valid else 1.0 for d in decisions])
    extra_calls = np.array([max(0, d.n_tool_calls - cfg.free_tool_calls) for d in decisions], dtype=float)
    rewards = adv - cfg.invalid_penalty * invalid - cfg.tool_cost * extra_calls
    if any_invalid:
        floor_adv = float(((q_all[n + 1:] - q_base) / cfg.reward_scale).min())
        valid_r = rewards[invalid == 0]
        cap = min(floor_adv, float(valid_r.min()) if valid_r.size else floor_adv)
        # cap - penalty - tool_cost <= every valid reference reward, whatever the executed action earned
        rewards = np.where(invalid == 1.0, np.minimum(adv, cap) - cfg.invalid_penalty - cfg.tool_cost * extra_calls, rewards)
    return q, q_base, rewards


def sample_groups(agent: AgentPolicy, states: list[FulfillmentEnv], group_size: int, temperature: float,
                  scoring: ScoringConfig, max_new_tokens: int | None = None, state_offset: int = 0
                  ) -> list[GroupSample]:
    """Sample ``group_size`` multi-turn decisions per state (batched) and score them."""
    envs = [s for s in states for _ in range(group_size)]  # tools are read-only, sharing is safe
    decisions = agent.run_decisions(envs, temperature=temperature, max_new_tokens=max_new_tokens)
    groups = []
    for j, s in enumerate(states):
        ds = decisions[j * group_size:(j + 1) * group_size]
        q, q_base, r = score_decisions(s, ds, scoring)
        groups.append(GroupSample(state_id=state_offset + j, regime=s.sc.name, seed=s.seed, hour=s.t, decisions=ds,
                                  q=q, q_base=q_base, rewards=r))
    return groups


def group_stats(groups: list[GroupSample]) -> dict:
    if not groups:
        return {}
    r = np.concatenate([g.rewards for g in groups])
    valid = np.concatenate([g.valid for g in groups])
    calls = [d.n_tool_calls for g in groups for d in g.decisions]
    zero_std = float(np.mean([np.std(g.rewards) < 1e-8 for g in groups]))
    return {"reward_mean": float(r.mean()), "reward_std": float(r.std()), "valid_rate": float(valid.mean()),
            "tool_calls_mean": float(np.mean(calls)), "zero_std_group_frac": zero_std,
            "adv_over_base_mean": float(np.mean([np.mean(g.q - g.q_base) for g in groups]))}
