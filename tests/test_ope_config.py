import numpy as np
import pytest
from tests_paths import REPO

from opsagent.ope.core import (
    TARGETS,
    FQIPolicy,
    add_feature_target,
    behaviour_policy,
    collect_logged_data,
    effective_sample_size,
    fit_fqe,
    fit_fqi,
    online_value,
    ope_estimates,
    softmax,
)
from opsagent.utils import apply_overrides, config_hash, deep_merge, load_config


@pytest.fixture(scope="module")
def logged():
    targets = {"greedy_soft": TARGETS["greedy_soft"], "static_soft": TARGETS["static_soft"]}
    beh = behaviour_policy(4.0, 0.2)
    targets["behaviour"] = beh
    return collect_logged_data("normal", 25, 4, 0, 5, beh, targets)


def test_is_equals_behaviour_when_target_is_behaviour(logged):
    est = ope_estimates(logged, "behaviour").estimates
    for k in ("IS", "WIS", "PDIS", "WPDIS"):
        assert np.isclose(est[k], est["behaviour_mean"])
    assert np.isclose(effective_sample_size(logged, "behaviour"), len(logged))


def test_fqe_dr_and_ess(logged):
    q = fit_fqe(logged, "greedy_soft", 4)
    est = ope_estimates(logged, "greedy_soft", q).estimates
    assert {"DM", "DR"} <= set(est) and all(np.isfinite(v) for v in est.values())
    assert 0 < effective_sample_size(logged, "static_soft") <= len(logged)


def test_fqi_policy_and_feature_target(logged):
    fqi = fit_fqi(logged, 4)
    add_feature_target(logged, "fqi_soft", lambda f: softmax(fqi.predict(f) / 50.0))
    assert np.isclose(logged[0][0]["target_probs"]["fqi_soft"].sum(), 1.0)
    from opsagent.eval.runner import run_episodes

    eps, _ = run_episodes(FQIPolicy(fqi, 5), "normal", [1, 2], 4)
    assert len(eps) == 2
    assert online_value(TARGETS["greedy_soft"], "normal", [1, 2], 4, 5).shape == (2,)


def test_configs_load_and_merge():
    for name in ("smoke", "full", "pilot", "ablation_grpo_no_kl"):
        cfg = load_config(REPO / "configs" / f"{name}.yaml")
        assert cfg["name"] == name
    pilot = load_config(REPO / "configs" / "pilot.yaml")
    assert pilot["train"]["grpo"]["kl_beta"] == 0.04 and pilot["train"]["grpo"]["iterations"] == 40
    cfg = load_config(REPO / "configs" / "smoke.yaml", ["train.grpo.kl_beta=0.0", "eval.episodes=7"])
    assert cfg["train"]["grpo"]["kl_beta"] == 0.0 and cfg["eval"]["episodes"] == 7
    with pytest.raises(ValueError):
        load_config(REPO / "configs" / "smoke.yaml", ["eval.regimes=[mars]"])
    with pytest.raises(ValueError):
        apply_overrides({}, ["novalue"])
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}
    assert config_hash({"x": 1}) == config_hash({"x": 1}) != config_hash({"x": 2})
