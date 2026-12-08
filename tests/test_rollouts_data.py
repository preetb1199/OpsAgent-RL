import numpy as np

from opsagent.policies.agent import AgentConfig, AgentPolicy
from opsagent.policies.heuristics import Decision, RolloutPlanner, estimate_q, make_baseline
from opsagent.policies.llm_backends import ScriptedBackend
from opsagent.rl.data import preference_pairs, rejection_sample, synthesize_teacher_trajectories
from opsagent.rl.rollouts import GroupSample, ScoringConfig, sample_groups, sample_states, score_decisions
from opsagent.sim.actions import deadline_greedy_plan, static_plan


def test_estimate_q_crn_paired(env):
    a = deadline_greedy_plan(env)
    q = estimate_q(env, [a, a, static_plan(env)], n_rollouts=2)
    assert q[0] == q[1]


def test_planner_beats_or_matches_greedy_in_expectation():
    from opsagent.eval.runner import run_episodes

    seeds = list(range(6))
    p, _ = run_episodes(RolloutPlanner(6, 1), "normal", seeds, 6)
    g, _ = run_episodes(make_baseline("deadline_greedy"), "normal", seeds, 6)
    assert np.mean([e["return"] for e in p]) >= np.mean([e["return"] for e in g])


def test_score_decisions_penalties(env):
    good = Decision(allocation=deadline_greedy_plan(env), n_tool_calls=1)
    bad = Decision(allocation=deadline_greedy_plan(env), valid=False, n_tool_calls=5)
    # Fail-closed default executes stop-work for invalid actions (strictly worse than greedy + penalty).
    cfg = ScoringConfig(n_rollouts=1, invalid_penalty=2.0, tool_cost=0.1, free_tool_calls=2)
    q, qb, r = score_decisions(env, [good, bad], cfg)
    assert np.isclose(q[0], qb) and r[1] <= r[0] - (2.0 + 0.3)
    # Legacy keep_previous preserves exact additive penalty delta when explicitly requested.
    cfg_leg = ScoringConfig(n_rollouts=1, invalid_penalty=2.0, tool_cost=0.1, free_tool_calls=2, invalid_policy="keep_previous")
    q2, qb2, r2 = score_decisions(env, [good, bad], cfg_leg)
    assert np.isclose(q2[0], qb2) and r2[1] <= r2[0] - (2.0 + 0.3)


def test_sample_states_and_groups():
    states = sample_states(["normal", "peak"], 4, 5, base_seed=1)
    assert len(states) == 4 and all(not s.done for s in states)
    agent = AgentPolicy(ScriptedBackend(noise=0.8, seed=2), AgentConfig())
    groups = sample_groups(agent, states, 3, 1.0, ScoringConfig(n_rollouts=1))
    assert len(groups) == 4 and all(len(g.decisions) == 3 and g.rewards.shape == (3,) for g in groups)


def test_preference_pairs_margin():
    d = [Decision(allocation={}, messages=[{"role": "assistant", "content": str(i)}]) for i in range(3)]
    g = GroupSample(0, "normal", 0, 0, d, np.zeros(3), 0.0, np.array([0.1, 1.0, -0.5]))
    pairs = preference_pairs([g], margin=0.5)
    assert len(pairs) == 1 and pairs[0]["chosen"][0]["content"] == "1" and pairs[0]["rejected"][0]["content"] == "2"
    assert preference_pairs([g], margin=5.0) == []


def test_rejection_sampling_and_teacher_data():
    agent = AgentPolicy(ScriptedBackend(noise=0.5, seed=3), AgentConfig())
    states = sample_states(["normal"], 3, 5, base_seed=2)
    kept, groups, st = rejection_sample(agent, states, 3, 1.0, ScoringConfig(n_rollouts=1), accept_margin=-1e9)
    assert st["accepted"] == 3 and all(k["messages"][-1]["role"] == "assistant" for k in kept)
    ex = synthesize_teacher_trajectories(["normal"], 2, 4, 0, AgentConfig(), {"n_candidates": 4, "n_rollouts": 1})
    assert len(ex) == 8 and all(e["valid"] for e in ex)
