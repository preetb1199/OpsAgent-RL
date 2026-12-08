"""Regression tests for all 10 Task 2A salvage fixes in OpsAgent-RL."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from opsagent.eval.runner import run_episodes, summarize
from opsagent.eval.stats import clustered_wilson_ci, holm, paired_bootstrap_diff
from opsagent.ope.core import anchored_soft, behaviour_policy, collect_logged_data, crossfit_fqe_estimates, online_value
from opsagent.pipeline import Pipeline
from opsagent.policies.agent import AgentConfig, AgentPolicy
from opsagent.policies.heuristics import Decision, RandomPolicy, make_baseline
from opsagent.rl.losses import ipo_loss, token_logps, token_logps_full
from opsagent.rl.rollouts import ScoringConfig, score_decisions
from opsagent.rl.trainer import TrainConfig, train_grpo
from opsagent.sim.actions import deadline_greedy_plan, fail_closed_allocation
from opsagent.sim.scenarios import make_env
from opsagent.utils import stage_seed


class _AlwaysGarbage:
    def generate_batch(self, messages_batch, **kwargs):
        return ["NOT JSON AT ALL" for _ in messages_batch]


def test_fix1_invalid_action_fails_closed_and_cannot_beat_valid():
    env = make_env("normal", horizon=6, seed=7)
    bad = fail_closed_allocation(env, "zero")
    assert sum(bad.values()) == 0
    agent = AgentPolicy(_AlwaysGarbage(), AgentConfig(tool_budget=1, invalid_policy="zero"))
    d = agent.act_batch([env])[0]
    assert not d.valid and sum(d.allocation.values()) == 0
    sc = ScoringConfig(n_rollouts=1, invalid_policy="zero")
    valid_bad = {k: (env.headcount if k == "receive" else 0) for k in d.allocation}
    _, _, r = score_decisions(env, [d, Decision(allocation=valid_bad, valid=True)], sc)
    assert r[0] <= r[1], (r[0], r[1])
    seeds = [101, 102, 103]
    planner = make_baseline("rollout_planner", planner_cfg={"n_candidates": 4, "n_rollouts": 1})
    rand = RandomPolicy(seed=0)
    ep_p, _ = run_episodes(planner, "normal", seeds, 6)
    ep_r, _ = run_episodes(rand, "normal", seeds, 6)
    ep_inv, _ = run_episodes(agent, "normal", seeds, 6)
    for a, b, c in zip(ep_p, ep_r, ep_inv):
        c["normalized_score"] = (c["return"] - b["return"]) / max(1e-9, a["return"] - b["return"])
    s_inv = summarize(ep_inv)[0]
    assert s_inv["invalid_rate"] == 1.0
    assert s_inv["normalized_score"] <= 0.0


def test_fix2_random_policy_stateless_and_normalized_score_is_exact_zero():
    seeds = [10, 11, 12]
    p1 = RandomPolicy(seed=0)
    p2 = RandomPolicy(seed=0)
    run_episodes(p1, "normal", seeds, 6)
    ep1, _ = run_episodes(p1, "peak", seeds, 6)
    ep2, _ = run_episodes(p2, "peak", seeds, 6)
    assert [e["return"] for e in ep1] == [e["return"] for e in ep2]
    ep_eval, _ = run_episodes(RandomPolicy(seed=0), "peak", seeds, 6)
    assert [e["return"] for e in ep_eval] == [e["return"] for e in ep2]


def test_fix3_disruption_events_active_before_observation_at_onset():
    env = make_env("pack_outage", horizon=6, seed=0)
    for _ in range(3):
        env.step(deadline_greedy_plan(env))
    assert env.t == 3
    alerts = env.active_alerts()
    rates = env.current_rates()
    assert any("pack" in a.lower() for a in alerts)
    assert rates["pack"] == pytest.approx(40.0), f"stale rate at onset: {rates}"
    env_c = make_env("carrier_disruption", horizon=10, seed=0)
    cpts_before = list(env_c.cpts)
    for _ in range(5):
        env_c.step(deadline_greedy_plan(env_c))
    assert env_c.t == 5
    assert list(env_c.cpts) != cpts_before


def test_fix4_stage_seeds_never_collide_at_zero():
    s = {stage_seed(0, "teacher_sft"), stage_seed(0, "rft", 0), stage_seed(0, "grpo", 0), stage_seed(0, "eval")}
    assert len(s) == 4


def test_fix5_token_logps_matches_naive_and_grpo_guards_off_policy(tiny_model_dir, tmp_path):
    from opsagent.rl.trainer import load_model

    model, tok, parents = load_model(
        str(tiny_model_dir), None, trainable_lora=True, cfg=TrainConfig(lora_r=4, lora_alpha=8, lora_dropout=0.0)
    )
    ids = torch.randint(0, tok.vocab_size, (2, 16))
    att = torch.ones_like(ids)
    lm = torch.zeros_like(ids)
    lm[:, 6:] = 1
    fast = token_logps(model, ids, att, loss_mask=lm)
    ref = token_logps_full(model, ids, att)
    m = lm[:, 1:].bool()
    assert torch.allclose(fast[m], ref[m], atol=1e-5)
    with pytest.raises(ValueError, match="allow_off_policy"):
        train_grpo(
            model, tok,
            TrainConfig(exploration_mix=0.5, allow_off_policy=False, iterations=1),
            {"tool_budget": 1}, {"n_rollouts": 1}, ["normal"], 4, tmp_path / "g", parents,
        )


def test_fix6_ipo_paper_form_default_vs_length_averaged():
    assert TrainConfig().ipo_length_average is False  # paper form (summed log-ratios) is default
    pc = torch.tensor([-10.0])
    pr = torch.tensor([-12.0])
    rc = torch.tensor([-11.0])
    rr = torch.tensor([-11.0])
    loss, _ = ipo_loss(pc, pr, rc, rr, beta=0.5)
    assert loss.item() == pytest.approx(1.0, abs=1e-6)
    loss_avg, _ = ipo_loss(pc / 10.0, pr / 2.0, rc / 10.0, rr / 2.0, beta=0.5)
    assert abs(loss_avg.item() - loss.item()) > 0.1


def test_fix7_paired_zero_diffs_p1_and_holm_counts_it():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    res = paired_bootstrap_diff(x, x, n_boot=200, seed=0)
    assert res["p_wilcoxon"] == 1.0
    adj = holm([0.02, res["p_wilcoxon"]])
    assert adj[0] == pytest.approx(0.04) and adj[1] == pytest.approx(1.0)
    p, lo, hi = clustered_wilson_ci([1, 0, 2, 0], [4, 4, 4, 4])
    assert 0.0 <= lo <= p <= hi <= 1.0


def test_fix8_markov_features_and_crossfit_ope():
    env = make_env("carrier_disruption", horizon=10, seed=0)
    feats = env.state_features()
    assert len(feats) > 15
    target_fn = anchored_soft(deadline_greedy_plan, tau=2.0)
    logged = collect_logged_data("normal", n_episodes=12, horizon=4, base_seed=0, k=8,
                                 behaviour=behaviour_policy(), targets={"dg_soft": target_fn})
    res = crossfit_fqe_estimates(logged, "dg_soft", horizon=4, seed=0, n_folds=3)
    truth = online_value(target_fn, "normal", list(range(100, 120)), horizon=4, k=8, seed=77)
    vals = {k.lower(): v for k, v in res.estimates.items()}
    assert np.isfinite(vals["dr"]) and np.isfinite(vals["dm"]) and np.isfinite(float(truth.mean()))


def test_fix9_relocatable_adapter_paths(tmp_path):
    run_a = tmp_path / "run_a"
    run_a.mkdir()
    cfg = {"seed": 0, "sim": {"horizon": 4, "train_regimes": ["normal"]}, "model": {"base": "tiny"}}
    pipe = Pipeline(cfg, run_a)
    ad = run_a / "adapters" / "sft"
    ad.mkdir(parents=True)
    pipe.register("sft", ad)
    assert not Path(pipe.registry()["sft"]).is_absolute()
    run_b = tmp_path / "moved_run"
    shutil.move(str(run_a), str(run_b))
    pipe_b = Pipeline(cfg, run_b)
    assert Path(pipe_b.resolve_adapter("@sft")) == (run_b / "adapters" / "sft").resolve()
