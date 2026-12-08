#!/usr/bin/env python
"""CPU-only sanity table of non-LLM baselines across regimes (no model or API needed).

python scripts/baseline_sanity.py --horizon 10 --episodes 20
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402

from opsagent.eval.runner import run_episodes  # noqa: E402
from opsagent.policies.heuristics import make_baseline  # noqa: E402
from opsagent.sim.scenarios import ID_REGIMES, OOD_REGIMES, regime_seed  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=20)
    a = ap.parse_args()
    names = ["random", "static", "backlog_proportional", "deadline_greedy", "rollout_planner"]
    print("regime".ljust(20) + "".join(n[:16].rjust(18) for n in names))
    for reg in ID_REGIMES + OOD_REGIMES:
        seeds = [regime_seed(reg, 4242, i) for i in range(a.episodes)]
        row = []
        for n in names:
            eps, _ = run_episodes(make_baseline(n), reg, seeds, a.horizon)
            row.append(f"{np.mean([e['return'] for e in eps]):>10.0f}/{np.mean([e['on_time_rate'] for e in eps]):.2f}")
        print(reg.ljust(20) + "".join(r.rjust(18) for r in row))
    print("cells: mean return / on-time rate")
