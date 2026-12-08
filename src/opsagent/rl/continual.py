"""Continual post-training across a sequence of operating regimes.

Strategies
* ``sequential`` – fine-tune the same LoRA adapter regime after regime (naive).
* ``replay``     – as sequential, mixing a fraction of earlier regimes' data (experience replay).
* ``joint``      – single run on all regimes' data (multi-task upper reference).

After every stage the policy is evaluated on every regime, giving a matrix R[i][j]
(score on regime j after stage i). Reported metrics (Lopez-Paz & Ranzato, 2017):
average final score, backward transfer BWT = mean_{j<K} (R[K-1][j] - R[j][j]) and
forgetting F = mean_{j<K} (max_{i<K-1} R[i][j] - R[K-1][j]).
"""
from __future__ import annotations

import logging
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np

from opsagent.rl.data import tokenize_sft
from opsagent.rl.trainer import TrainConfig, load_model, train_sft

log = logging.getLogger(__name__)


def continual_metrics(R: np.ndarray) -> dict:
    R = np.asarray(R, dtype=float)
    K = R.shape[0]
    final = R[-1]
    out = {"avg_final": float(np.nanmean(final))}
    if K > 1:
        out["bwt"] = float(np.nanmean([R[-1, j] - R[j, j] for j in range(K - 1)]))
        out["forgetting"] = float(np.nanmean([np.nanmax(R[: K - 1, j]) - R[-1, j] for j in range(K - 1)]))
    return out


def run_continual(base: str, stages: list[str], data_by_regime: dict[str, list[dict]], cfg: TrainConfig,
                  strategies: list[str], replay_ratio: float, eval_fn: Callable[[str], dict[str, float]],
                  out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    rng = random.Random(cfg.seed)
    results: dict[str, dict] = {}
    for strategy in strategies:
        sdir = out_dir / strategy
        if strategy == "joint":
            model, tok, parents = load_model(base, None, trainable_lora=True, cfg=cfg)
            data = [ex for r in stages for ex in data_by_regime[r]]
            train_sft(model, tok, tokenize_sft(tok, data, cfg.max_length), cfg, sdir / "joint", parents)
            del model
            scores = eval_fn(str((sdir / "joint").resolve()))
            R = np.array([[scores[r] for r in stages]])
            results[strategy] = {"matrix": R.tolist(), "stages": stages, "avg_final": float(np.mean(R[-1]))}
            continue
        adapter: str | None = None
        seen: list[dict] = []
        rows = []
        for i, regime in enumerate(stages):
            cur = list(data_by_regime[regime])
            train = list(cur)
            if strategy == "replay" and seen:
                k = min(len(seen), int(round(replay_ratio * len(cur))))
                train += rng.sample(seen, k)
            if adapter is None:
                model, tok, parents = load_model(base, None, trainable_lora=True, cfg=cfg)
            else:
                model, tok, parents = load_model(base, adapter, continue_adapter=True, cfg=cfg)
            stage_dir = sdir / f"stage{i}_{regime}"
            res = train_sft(model, tok, tokenize_sft(tok, train, cfg.max_length), cfg, stage_dir, parents,
                            {"stage": "continual", "strategy": strategy, "regime": regime})
            del model
            adapter = str(stage_dir.resolve())
            seen += cur
            scores = eval_fn(adapter)
            rows.append([scores[r] for r in stages])
            log.info("continual[%s] after %s: %s (train loss %.3f)", strategy, regime,
                     {r: round(v, 3) for r, v in scores.items()}, res["final_loss"])
        R = np.array(rows)
        results[strategy] = {"matrix": R.tolist(), "stages": stages, **continual_metrics(R)}
    return results
