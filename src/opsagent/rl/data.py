"""Training-data generation for agent post-training.

* ``synthesize_teacher_trajectories`` – step-by-step reasoning + tool-use traces whose
  committed action is the rollout planner's (simulator-grounded teacher). States are
  visited with DART-style action noise so the student sees recovery situations, while
  the *label* is always the teacher's action.
* ``rejection_sample`` – sample G multi-turn decisions per state from any agent backend
  (current policy or an API teacher), keep the best one if it beats the base heuristic
  by ``accept_margin`` (rejection-sampling fine-tuning / expert iteration data).
* ``preference_pairs`` – best-vs-worst decisions per state with a reward gap of at
  least ``margin`` (DPO / IPO data; on-policy samples of the model, but at heuristic-sampled states).

``base_seed`` arguments are expected to come from ``opsagent.utils.stage_seed`` so that teacher data,
RFT rounds, GRPO iterations and evaluation never replay each other's episodes.
"""
from __future__ import annotations

import logging

import numpy as np

from opsagent.memory.store import SemanticMemory
from opsagent.policies.agent import AgentConfig, AgentPolicy
from opsagent.policies.heuristics import RolloutPlanner
from opsagent.policies.llm_backends import ScriptedBackend
from opsagent.rl.rollouts import GroupSample, ScoringConfig, sample_groups
from opsagent.sim.actions import candidate_plans
from opsagent.sim.fulfillment import FulfillmentEnv
from opsagent.sim.scenarios import make_env, regime_seed
from opsagent.utils import derive_seed

log = logging.getLogger(__name__)


def synthesize_teacher_trajectories(regimes: list[str], n_episodes: int, horizon: int, base_seed: int,
                                    agent_cfg: AgentConfig, planner_cfg: dict | None = None,
                                    state_noise: float = 0.2, semantic: SemanticMemory | None = None,
                                    tool_prob: float = 0.9) -> list[dict]:
    planner = RolloutPlanner(n_candidates=int((planner_cfg or {}).get("n_candidates", 8)),
                             n_rollouts=int((planner_cfg or {}).get("n_rollouts", 2)))
    backend = ScriptedBackend(action_fn=lambda e: planner.plan(e)[0], noise=0.0, tool_prob=tool_prob,
                              seed=base_seed, name="planner_teacher")
    agent = AgentPolicy(backend, agent_cfg, semantic=semantic)
    rng = np.random.default_rng(derive_seed("teacher_state_noise", base_seed))
    examples: list[dict] = []
    for regime in regimes:
        envs = [make_env(regime, regime_seed(regime, base_seed, i), horizon) for i in range(n_episodes)]
        while not envs[0].done:
            decisions = agent.run_decisions(envs)
            for e, d in zip(envs, decisions):
                examples.append({"messages": d.messages, "regime": regime, "seed": e.seed, "hour": e.t,
                                 "valid": d.valid, "source": "planner_teacher"})
                if rng.random() < state_noise:
                    cands = candidate_plans(e, 8)
                    e.step(cands[int(rng.integers(len(cands)))])
                else:
                    e.step(d.allocation)
    log.info("synthesised %d teacher decision traces", len(examples))
    return examples


def rejection_sample(agent: AgentPolicy, states: list[FulfillmentEnv], group_size: int, temperature: float,
                     scoring: ScoringConfig, accept_margin: float = 0.0, max_new_tokens: int | None = None
                     ) -> tuple[list[dict], list[GroupSample], dict]:
    groups = sample_groups(agent, states, group_size, temperature, scoring, max_new_tokens)
    kept = []
    for g in groups:
        valid = g.valid
        if not valid.any():
            continue
        r = np.where(valid, g.rewards, -np.inf)
        i = int(np.argmax(r))
        if r[i] >= accept_margin:
            kept.append({"messages": g.decisions[i].messages, "regime": g.regime, "seed": g.seed, "hour": g.hour,
                         "reward": float(g.rewards[i]), "source": f"rejection_sampling:{agent.name}"})
    stats = {"states": len(groups), "accepted": len(kept), "accept_rate": len(kept) / max(1, len(groups))}
    return kept, groups, stats


def preference_pairs(groups: list[GroupSample], margin: float = 0.25) -> list[dict]:
    pairs = []
    for g in groups:
        if len(g.decisions) < 2:
            continue
        i, j = int(np.argmax(g.rewards)), int(np.argmin(g.rewards))
        gap = float(g.rewards[i] - g.rewards[j])
        if i == j or gap < margin:
            continue
        pairs.append({"chosen": g.decisions[i].messages, "rejected": g.decisions[j].messages, "gap": gap,
                      "regime": g.regime, "seed": g.seed, "hour": g.hour,
                      "chosen_valid": g.decisions[i].valid, "rejected_valid": g.decisions[j].valid})
    return pairs


def tokenize_sft(tokenizer, examples: list[dict], max_length: int) -> list[tuple[list[int], list[int]]]:
    from opsagent.rl.chat import encode_with_assistant_mask

    out = []
    for ex in examples:
        ids, mask = encode_with_assistant_mask(tokenizer, ex["messages"], max_length)
        if sum(mask) > 0:
            out.append((ids, mask))
    return out
