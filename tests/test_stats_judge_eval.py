import math

import numpy as np

from opsagent.eval.judge import Judge, parse_score, validate_judge
from opsagent.eval.runner import add_reference_metrics, paired_comparisons, run_episodes, summarize
from opsagent.eval.stats import auroc, bootstrap_ci, holm, paired_bootstrap_diff, spearman_with_ci, wilson_ci
from opsagent.policies.heuristics import make_baseline


def test_wilson_and_bootstrap():
    p, lo, hi = wilson_ci(0, 20)
    assert p == 0 and lo == 0 and 0 < hi < 0.2
    m, lo, hi = bootstrap_ci(np.arange(100))
    assert lo < m < hi
    assert all(math.isnan(v) for v in wilson_ci(0, 0))


def test_holm_monotone_and_nan():
    adj = holm([0.01, 0.04, float("nan"), 0.03])
    assert math.isnan(adj[2]) and adj[0] == 0.03 and adj[3] == adj[1] == 0.06


def test_auroc_and_spearman():
    assert auroc([3, 2, 1, 0], [1, 1, 0, 0]) == 1.0
    assert auroc([1, 1], [1, 0]) == 0.5
    assert spearman_with_ci([1, 2, 3, 4], [2, 4, 6, 8])["rho"] == 1.0


def test_paired_diff():
    r = paired_bootstrap_diff([2, 3, 4, 5, 6], [1, 2, 3, 4, 5])
    assert r["mean_diff"] == 1.0 and r["ci_low"] == r["ci_high"] == 1.0


def test_runner_metrics_and_paired():
    seeds = [1, 2, 3, 4, 5]
    eps = []
    for name in ("deadline_greedy", "static"):
        e, steps = run_episodes(make_baseline(name), "normal", seeds, 4, record_steps=True)
        eps += e
        assert len(steps) == 5 * 4
    ref = {("normal", s): {"planner": 1000.0, "random": -1000.0} for s in seeds}
    add_reference_metrics(eps, ref)
    rows = summarize(eps, n_boot=200)
    assert {r["policy"] for r in rows} == {"deadline_greedy", "static"}
    assert all(0 <= r["on_time_rate"] <= 1 and r["invalid_rate"] == 0 for r in rows)
    cmp_ = paired_comparisons(eps, "deadline_greedy")
    assert len(cmp_) == 1 and cmp_[0]["n"] == 5 and "p_holm" in cmp_[0]


def test_judge_parse_and_validation():
    assert parse_score('{"score": 4, "issues": []}') == 4.0
    assert parse_score("garbage") is None
    steps = [{"observation": {"queues": {"receive": 10, "stow": 10, "pick": 500, "pack": 300, "ship": 100}},
              "allocation": {"receive": i, "stow": 2, "pick": 10 - i, "pack": 8, "ship": 4}, "thought": "x" * i,
              "advantage": float(-30 * i)} for i in range(10)]
    scores = Judge(None, "grounded").score(steps)
    v = validate_judge(steps, scores, bad_delta=100)
    assert v["parse_rate"] == 1.0 and v["spearman"]["rho"] > 0.5 and "length_bias_slope" in v
