import numpy as np
import pytest

from opsagent.sim.actions import deadline_greedy_plan, largest_remainder
from opsagent.sim.fulfillment import PROCESSES, Event, FulfillmentEnv, ScenarioConfig
from opsagent.sim.scenarios import ID_REGIMES, OOD_REGIMES, make_env, regime_seed


def _units_in_system(e):
    return sum(e.pick_q) + sum(e.pack_q) + sum(e.ship_q)


def test_outbound_conservation(env):
    """arrived = shipped + missed + still in queues (per step accounting)."""
    while not env.done:
        env.step(deadline_greedy_plan(env))
        assert env.cum["arrived_out"] >= env.cum["shipped"] + env.cum["missed"]
    assert env.cum["arrived_out"] == env.cum["shipped"] + env.cum["missed"] + _units_in_system(env)


def test_queues_nonnegative_all_regimes():
    for r in ID_REGIMES + OOD_REGIMES:
        e = make_env(r, 1, 8)
        rng = np.random.default_rng(0)
        while not e.done:
            w = rng.dirichlet(np.ones(5))
            e.step(largest_remainder(dict(zip(PROCESSES, w)), e.headcount))
            assert min(e.pick_q + e.pack_q + e.ship_q + [e.receive_q, e.stow_q]) >= 0


def test_same_seed_same_trajectory():
    a, b = make_env("peak", 11, 6), make_env("peak", 11, 6)
    while not a.done:
        ra, rb = a.step(deadline_greedy_plan(a)), b.step(deadline_greedy_plan(b))
        assert ra.reward == rb.reward


def test_crn_clone_identical_futures_for_same_action(env):
    c1, c2 = env.clone(), env.clone()
    plan = deadline_greedy_plan(env)
    assert c1.step(plan).reward == c2.step(plan).reward
    # randomness is action independent: arrivals after different actions are identical
    d1, d2 = env.clone(), env.clone()
    d1.step(plan)
    d2.step({p: 0 for p in PROCESSES})
    assert d1.cum["arrived_out"] == d2.cum["arrived_out"]
    assert d1.headcount == d2.headcount


def test_invalid_allocation_falls_back(env):
    res = env.step({"pick": 10_000})
    assert res.info["valid"] is False
    assert sum(res.info["allocation"].values()) <= 40


def test_missed_units_counted_at_cpt():
    sc = ScenarioConfig(horizon=4, cpt_hours=(3, 4), out_rate=500, in_rate=0, absenteeism=0.0)
    e = FulfillmentEnv(sc, seed=0)
    while not e.done:
        e.step({p: 0 for p in PROCESSES})  # nobody works: everything due must be missed
    assert e.cum["shipped"] == 0
    assert e.cum["missed"] == e.cum["arrived_out"] > 0


def test_cpt_shift_event_and_alert_visibility():
    sc = ScenarioConfig(horizon=8, cpt_hours=(4, 6, 8), events=[Event("cpt_shift", 2, 1, 1, -1, "pulled")])
    e = FulfillmentEnv(sc, seed=0)
    assert e.active_alerts() == []
    e.step(deadline_greedy_plan(e))
    assert e.active_alerts() == ["pulled"]
    e.step(deadline_greedy_plan(e))
    e.step(deadline_greedy_plan(e))
    assert e.cpts[1] == 5


def test_projection_does_not_mutate(env):
    before = (env.t, env.receive_q, list(env.pick_q), env.rng.bit_generator.state["state"]["state"])
    env.project_one_hour(deadline_greedy_plan(env))
    assert before == (env.t, env.receive_q, list(env.pick_q), env.rng.bit_generator.state["state"]["state"])


def test_features_fixed_length(env):
    n = len(env.state_features())
    m = len(env.plan_features(deadline_greedy_plan(env)))
    env.step(deadline_greedy_plan(env))
    assert len(env.state_features()) == n and len(env.plan_features(deadline_greedy_plan(env))) == m


def test_regime_seeds_distinct_and_unknown_regime():
    assert len({regime_seed("normal", 0, i) for i in range(100)}) == 100
    assert regime_seed("normal", 0, 0) != regime_seed("peak", 0, 0)
    with pytest.raises(ValueError):
        make_env("nope", 0)


def test_step_after_done_raises():
    e = make_env("normal", 0, 3)
    while not e.done:
        e.step(deadline_greedy_plan(e))
    with pytest.raises(RuntimeError):
        e.step(deadline_greedy_plan(e))
