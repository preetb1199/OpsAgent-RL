"""Off-policy evaluation (OPE) and offline RL over a per-state candidate-plan library.

Setting: finite horizon T, undiscounted. At each decision state the library proposes K
candidate allocations; a stochastic *behaviour* policy picks one and logs its propensity.
Target policies are distributions over the same candidates, so importance ratios are
well defined (the behaviour policy has full support by construction).

Estimators
* IS / WIS              – trajectory-level importance sampling (ordinary / self-normalised)
* PDIS / WPDIS          – per-decision importance sampling (ordinary / weighted)
* DM (FQE)              – direct method with fitted-Q evaluation
* DR                    – per-decision doubly robust (Jiang & Li, 2016) with FQE control variate
Offline RL
* FQI                   – fitted-Q iteration (finite horizon) with gradient-boosted trees;
                          greedy policy over the candidate library.

Cross-fitting
    ``crossfit_fqe_estimates`` / ``crossfit_fqi_policy_eval`` split the logged data BY EPISODE: the
    Q-function (and, for FQI policies, the policy itself) is fitted on the training episodes and DM / DR
    are evaluated on the held-out episodes. Fitting and evaluating on the same trajectories (the
    historical behaviour, still available via ``fit_fqe`` + ``ope_estimates``) makes DM / DR optimistic
    and breaks the independence DR's variance / CI claims rely on.

Assumptions (what these estimates do and do NOT guarantee)
    1. Positivity / support: the behaviour policy puts mass ``>= eps / K`` on every library candidate, so
       ratios are bounded by ``K / eps`` and IS is unbiased for any *library-supported* target. Targets
       outside the candidate library (e.g. an arbitrary integer allocation) cannot be evaluated. The
       ratio variance still grows exponentially with the horizon (ESS is reported).
    2. Known behaviour propensities: ``pb`` is the exact probability under which the logged action was
       drawn (analytic here); with learned propensities IS / DR would inherit their error.
    3. Finite horizon T and undiscounted return; Q-functions are fitted with a *time-indexed* backup
       (T sweeps) on features that contain the hour, so ``V(s_T) = 0``.
    4. Markov state: ``FulfillmentEnv.state_features`` contains queues, ALL CPT buckets and times, rate
       multipliers, previous allocation, headcount, hour, demand profile and every scheduled event
       (announced / effective / time-to-effect). The regime constants (arrival rates, absenteeism) are
       held fixed within one OPE run and are not features, so Q is regime-specific; the candidate library
       depends on the episode seed only through random fill-in candidates beyond the 8 fixed ones.
    5. No unobserved confounding: the behaviour policy is a function of the logged state only.
    6. Ground truth is a Monte-Carlo estimate (``online_value``) with its own sampling error.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from opsagent.policies.heuristics import Decision, Policy
from opsagent.sim.actions import candidate_plans, deadline_greedy_plan, l1, proportional_plan, static_plan
from opsagent.sim.fulfillment import PROCESSES, FulfillmentEnv
from opsagent.sim.scenarios import make_env, regime_seed

log = logging.getLogger(__name__)

ProbFn = Callable[[FulfillmentEnv, list[dict]], np.ndarray]


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / e.sum()


def anchored_soft(anchor: Callable[[FulfillmentEnv], dict], tau: float) -> ProbFn:
    """Boltzmann distribution over candidates by L1 distance to an anchor heuristic's plan."""
    def fn(env: FulfillmentEnv, cands: list[dict]) -> np.ndarray:
        a = anchor(env)
        return softmax(-np.array([l1(c, a) for c in cands], dtype=float) / tau)
    return fn


def behaviour_policy(tau: float = 4.0, eps: float = 0.2) -> ProbFn:
    soft = anchored_soft(deadline_greedy_plan, tau)

    def fn(env, cands):
        return (1 - eps) * soft(env, cands) + eps / len(cands)
    return fn


TARGETS: dict[str, ProbFn] = {
    "greedy_sharp": anchored_soft(deadline_greedy_plan, 1.0),
    "greedy_soft": anchored_soft(deadline_greedy_plan, 3.0),
    "proportional_soft": anchored_soft(proportional_plan, 2.0),
    "static_soft": anchored_soft(static_plan, 2.0),
}


def sa_features(env: FulfillmentEnv, cand: dict) -> np.ndarray:
    return np.concatenate([env.state_features(), env.plan_features(cand), [env.t / env.sc.horizon]])


def scoring_prompt(env: FulfillmentEnv) -> list[dict]:
    from opsagent.policies.agent import NO_TOOLS_SYSTEM

    user = ("Current state: " + json.dumps(env.observe(), separators=(",", ":")) + "\nCPT status: "
            + json.dumps(env.cpt_status(), separators=(",", ":")))
    return [{"role": "system", "content": NO_TOOLS_SYSTEM}, {"role": "user", "content": user}]


def candidate_completion(c: dict) -> str:
    return json.dumps({"allocation": {p: int(c[p]) for p in PROCESSES}})


def llm_target(backend, tau: float = 1.0) -> ProbFn:
    """Read out an LLM policy over the candidate library via completion log-likelihoods."""
    def fn(env, cands):
        lp = backend.score_completions(scoring_prompt(env), [candidate_completion(c) for c in cands])
        return softmax(np.asarray(lp, dtype=float) / tau)
    return fn


# =============================================================================== logging
def collect_logged_data(regime: str, n_episodes: int, horizon: int, base_seed: int, k: int,
                        behaviour: ProbFn, targets: dict[str, ProbFn]) -> list[list[dict]]:
    rng = np.random.default_rng(base_seed)
    episodes = []
    for i in range(n_episodes):
        env = make_env(regime, regime_seed(regime, base_seed, i), horizon)
        steps = []
        while not env.done:
            cands = candidate_plans(env, k)
            pb = behaviour(env, cands)
            a = int(rng.choice(len(cands), p=pb))
            feats = np.stack([sa_features(env, c) for c in cands])
            tp = {name: fn(env, cands) for name, fn in targets.items()}
            res = env.step(cands[a])
            steps.append({"t": len(steps), "feats": feats, "a": a, "pb": pb, "reward": res.reward,
                          "target_probs": tp})
        episodes.append(steps)
    return episodes


def online_value(prob_fn: ProbFn, regime: str, seeds: list[int], horizon: int, k: int, seed: int = 0) -> np.ndarray:
    """Ground-truth episode returns of a stochastic candidate-library policy."""
    rng = np.random.default_rng(seed)
    out = []
    for s in seeds:
        env = make_env(regime, s, horizon)
        while not env.done:
            cands = candidate_plans(env, k)
            p = prob_fn(env, cands)
            env.step(cands[int(rng.choice(len(cands), p=p))])
        out.append(env.cum["reward"])
    return np.asarray(out)


# =============================================================================== fitted Q
def _fit_q(episodes: list[list[dict]], next_value: Callable[[np.ndarray, dict], float], n_iter: int,
           seed: int = 0) -> HistGradientBoostingRegressor | None:
    X = np.stack([st["feats"][st["a"]] for ep in episodes for st in ep])
    model = None
    for _ in range(n_iter):
        y = []
        for ep in episodes:
            for j, st in enumerate(ep):
                v = 0.0
                if j + 1 < len(ep) and model is not None:
                    nxt = ep[j + 1]
                    v = next_value(model.predict(nxt["feats"]), nxt)
                y.append(st["reward"] + v)
        model = HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.1, random_state=seed)
        model.fit(X, np.asarray(y))
    return model


def fit_fqe(episodes: list[list[dict]], target: str, horizon: int, seed: int = 0):
    return _fit_q(episodes, lambda q, nxt: float(np.dot(nxt["target_probs"][target], q)), horizon, seed)


def fit_fqi(episodes: list[list[dict]], horizon: int, seed: int = 0):
    return _fit_q(episodes, lambda q, nxt: float(np.max(q)), horizon, seed)


# =============================================================================== estimators
@dataclass
class OPEResult:
    estimates: dict[str, float]
    per_episode: dict[str, np.ndarray]


def ope_estimates(episodes: list[list[dict]], target: str, q_model=None) -> OPEResult:
    G = np.array([sum(st["reward"] for st in ep) for ep in episodes])
    rho = [np.array([st["target_probs"][target][st["a"]] / st["pb"][st["a"]] for st in ep]) for ep in episodes]
    W = np.array([np.prod(r) for r in rho])
    is_ep = W * G
    pdis_ep = np.array([sum(np.prod(r[: t + 1]) * ep[t]["reward"] for t in range(len(ep)))
                        for r, ep in zip(rho, episodes)])
    T = max(len(ep) for ep in episodes)
    wpdis = 0.0
    for t in range(T):
        w_t = np.array([np.prod(r[: t + 1]) if t < len(r) else 0.0 for r in rho])
        r_t = np.array([ep[t]["reward"] if t < len(ep) else 0.0 for ep in episodes])
        if w_t.sum() > 0:
            wpdis += float((w_t * r_t).sum() / w_t.sum())
    est = {"IS": float(is_ep.mean()), "WIS": float(is_ep.sum() / W.sum()) if W.sum() > 0 else float("nan"),
           "PDIS": float(pdis_ep.mean()), "WPDIS": wpdis, "behaviour_mean": float(G.mean())}
    per = {"IS": is_ep, "PDIS": pdis_ep, "behaviour_mean": G}
    if q_model is not None:
        dm_ep, dr_ep = [], []
        for r, ep in zip(rho, episodes):
            qs = [q_model.predict(st["feats"]) for st in ep]
            v = [float(np.dot(st["target_probs"][target], q)) for st, q in zip(ep, qs)]
            dm_ep.append(v[0])
            w_prev, total = 1.0, 0.0
            for t, st in enumerate(ep):
                w_t = w_prev * r[t]
                total += w_t * (st["reward"] - qs[t][st["a"]]) + w_prev * v[t]
                w_prev = w_t
            dr_ep.append(total)
        est["DM"] = float(np.mean(dm_ep))
        est["DR"] = float(np.mean(dr_ep))
        per["DM"] = np.asarray(dm_ep)
        per["DR"] = np.asarray(dr_ep)
    return OPEResult(estimates=est, per_episode=per)


def effective_sample_size(episodes: list[list[dict]], target: str) -> float:
    W = np.array([np.prod([st["target_probs"][target][st["a"]] / st["pb"][st["a"]] for st in ep]) for ep in episodes])
    return float(W.sum() ** 2 / (W**2).sum()) if (W**2).sum() > 0 else 0.0


# =============================================================================== FQI policy
class FQIPolicy(Policy):
    def __init__(self, model, k: int = 8, name: str = "fqi_offline_rl"):
        self.model = model
        self.k = k
        self.name = name

    def act_batch(self, envs):
        out = []
        for e in envs:
            cands = candidate_plans(e, self.k)
            q = self.model.predict(np.stack([sa_features(e, c) for c in cands]))
            out.append(Decision(allocation=cands[int(np.argmax(q))]))
        return out


def fqi_prob_fn(model, tau: float = 50.0) -> ProbFn:
    def fn(env, cands):
        q = model.predict(np.stack([sa_features(env, c) for c in cands]))
        return softmax(np.asarray(q) / tau)
    return fn


def add_feature_target(episodes: list[list[dict]], name: str, fn: Callable[[np.ndarray], np.ndarray]) -> None:
    """Attach probabilities of a target policy that depends only on logged features (e.g. soft FQI)."""
    for ep in episodes:
        for st in ep:
            st["target_probs"][name] = fn(st["feats"])


# =============================================================================== episode-level cross-fitting
def episode_folds(n: int, n_folds: int, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Disjoint-by-episode ``(train_idx, test_idx)`` folds (random permutation, near-equal sizes)."""
    if n_folds < 2 or n < n_folds:
        raise ValueError(f"need 2 <= n_folds <= n_episodes, got n_folds={n_folds}, n={n}")
    perm = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(perm, n_folds)
    return [(np.concatenate([parts[j] for j in range(n_folds) if j != f]), parts[f]) for f in range(n_folds)]


def crossfit_fqe_estimates(episodes: list[list[dict]], target: str, horizon: int, seed: int = 0,
                           n_folds: int = 3) -> OPEResult:
    """IS / PDIS use all episodes; DM and DR are out-of-fold (Q fitted on train episodes, scored on held-out)."""
    base = ope_estimates(episodes, target)
    dm = np.zeros(len(episodes))
    dr = np.zeros(len(episodes))
    for tr, te in episode_folds(len(episodes), n_folds, seed):
        q = fit_fqe([episodes[i] for i in tr], target, horizon, seed)
        res = ope_estimates([episodes[i] for i in te], target, q)
        dm[te], dr[te] = res.per_episode["DM"], res.per_episode["DR"]
    est = {**base.estimates, "DM": float(dm.mean()), "DR": float(dr.mean())}
    return OPEResult(estimates=est, per_episode={**base.per_episode, "DM": dm, "DR": dr})


def _with_target(episodes: list[list[dict]], name: str, fn: Callable[[np.ndarray], np.ndarray]
                 ) -> list[list[dict]]:
    """Copies of the episodes (shared arrays) with an extra feature-only target policy attached."""
    return [[{**st, "target_probs": {**st["target_probs"], name: fn(st["feats"])}} for st in ep] for ep in episodes]


def crossfit_fqi_policy_eval(episodes: list[list[dict]], horizon: int, regime: str, truth_seeds: list[int], k: int,
                             tau: float = 50.0, seed: int = 0, n_folds: int = 3) -> dict:
    """Honest OPE of the *fitted* soft-FQI policy.

    For each fold: fit FQI on the training episodes, form its softmax policy, fit FQE for that policy on the
    training episodes and estimate its value on the HELD-OUT episodes; the ground truth is that fold policy's
    online value. Fold results are averaged (weighted by held-out size), so the estimate and the truth refer
    to the same (random) object: 'policy fitted by the same procedure on ~(n_folds-1)/n_folds of the data'.
    """
    folds = episode_folds(len(episodes), n_folds, seed)
    acc: dict[str, float] = {}
    truth, ess, tot = 0.0, 0.0, 0
    for tr, te in folds:
        fqi = fit_fqi([episodes[i] for i in tr], horizon, seed)
        def fn(f: np.ndarray, m=fqi) -> np.ndarray:
            return softmax(m.predict(f) / tau)

        train = _with_target([episodes[i] for i in tr], "fqi_soft", fn)
        test = _with_target([episodes[i] for i in te], "fqi_soft", fn)
        res = ope_estimates(test, "fqi_soft", fit_fqe(train, "fqi_soft", horizon, seed))
        w = len(te)
        for key, v in res.estimates.items():
            acc[key] = acc.get(key, 0.0) + w * v
        truth += w * float(online_value(fqi_prob_fn(fqi, tau), regime, truth_seeds, horizon, k).mean())
        ess += w * effective_sample_size(test, "fqi_soft")
        tot += w
    return {"estimates": {key: v / tot for key, v in acc.items()}, "truth": truth / tot, "ess": ess / tot,
            "n_folds": n_folds}
