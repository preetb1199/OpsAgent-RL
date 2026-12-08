from opsagent.sim.actions import (
    candidate_plans,
    deadline_greedy_plan,
    largest_remainder,
    proportional_plan,
    scale_to_headcount,
    validate_allocation,
)
from opsagent.sim.fulfillment import PROCESSES
from opsagent.sim.scenarios import ID_REGIMES, OOD_REGIMES, make_env


def test_largest_remainder_exact_total():
    for total in (0, 1, 7, 40):
        out = largest_remainder({"pick": 1.3, "pack": 2.2, "ship": 0.5}, total)
        assert sum(out.values()) == total and all(v >= 0 for v in out.values())
    assert sum(largest_remainder({}, 5).values()) == 5


def test_validate_allocation_cases():
    fb = {p: 2 for p in PROCESSES}
    ok = validate_allocation({"Pick": "3", "pack": 2.6}, 10, fb)
    assert ok[1] and ok[0]["pick"] == 3 and ok[0]["pack"] == 3 and ok[0]["ship"] == 0
    for bad in ([1, 2], {"pick": -1}, {"pick": "x"}, {"robots": 3}, {"pick": True}, {"pick": float("nan")},
                {"pick": 11}):
        alloc, valid, reason = validate_allocation(bad, 10, fb)
        assert not valid and reason and sum(alloc.values()) <= 10


def test_scale_to_headcount():
    assert sum(scale_to_headcount({p: 10 for p in PROCESSES}, 20).values()) == 20


def test_heuristics_feasible_everywhere():
    for r in ID_REGIMES + OOD_REGIMES:
        e = make_env(r, 5, 8)
        while not e.done:
            for f in (deadline_greedy_plan, proportional_plan):
                a = f(e)
                assert sum(a.values()) <= e.headcount and min(a.values()) >= 0
            e.step(deadline_greedy_plan(e))


def test_candidate_library_distinct_feasible_deterministic():
    e = make_env("peak", 2, 6)
    c1, c2 = candidate_plans(e, 8), candidate_plans(e, 8)
    assert c1 == c2 and len(c1) == 8
    assert len({tuple(c[p] for p in PROCESSES) for c in c1}) == 8
    assert all(sum(c.values()) <= e.headcount for c in c1)
