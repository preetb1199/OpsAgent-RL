"""End-to-end experiment pipeline. Every stage reads/writes inside one run directory.

Stages (configurable order via ``stages:`` in the YAML config):
  teacher_data -> sft -> rft -> preference_data -> dpo -> ipo -> grpo -> continual ->
  evaluate -> reflexion -> ope -> judge -> report
"""
from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from opsagent.memory.store import SemanticMemory, make_embedder
from opsagent.policies.agent import AgentConfig, AgentPolicy
from opsagent.policies.heuristics import estimate_q, make_baseline
from opsagent.policies.llm_backends import ScriptedBackend, build_tiny_model
from opsagent.sim.actions import deadline_greedy_plan
from opsagent.sim.scenarios import ID_REGIMES, make_env, regime_seed
from opsagent.utils import read_json, read_jsonl, seed_everything, stage_seed, write_json, write_jsonl

log = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _portable_path(path: str | Path, root: Path) -> str:
    """``path`` relative to ``root`` (posix) if it lies inside it, else the absolute resolved path."""
    p, r = Path(path).resolve(), Path(root).resolve()
    try:
        return p.relative_to(r).as_posix()
    except ValueError:
        return str(p)


class Pipeline:
    def __init__(self, cfg: dict, run_dir: Path):
        self.cfg = cfg
        self.run = Path(run_dir)
        self.seed = int(cfg["seed"])
        self.horizon = int(cfg["sim"]["horizon"])
        self.train_regimes = list(cfg["sim"].get("train_regimes", ID_REGIMES))
        self.agent_cfg = dict(cfg.get("agent", {}))
        self.scoring = dict(cfg.get("scoring", {}))
        # one switch for what is executed on invalid model output (default: fail closed = stop-work)
        self.invalid_policy = str(cfg.get("invalid_policy", "zero"))
        self.agent_cfg.setdefault("invalid_policy", self.invalid_policy)
        self.scoring.setdefault("invalid_policy", self.invalid_policy)
        self.registry_path = self.run / "adapters.json"
        self._semantic: SemanticMemory | None = None
        seed_everything(self.seed)

    # ------------------------------------------------------------------ shared resources
    @property
    def semantic(self) -> SemanticMemory | None:
        if not self.agent_cfg.get("use_sop", False):
            return None
        if self._semantic is None:
            sop_dir = Path(self.cfg.get("memory", {}).get("sop_dir", REPO_ROOT / "data" / "sops"))
            self._semantic = SemanticMemory.from_dir(sop_dir, make_embedder(self.cfg.get("memory", {}).get(
                "embedder", "hashing")))
        return self._semantic

    def registry(self) -> dict:
        return read_json(self.registry_path) if self.registry_path.exists() else {}

    def register(self, name: str, path: str | Path) -> None:
        """Record an adapter in ``adapters.json``; paths inside the run dir are stored RELATIVE to it."""
        reg = self.registry()
        reg[name] = _portable_path(path, self.run)
        write_json(self.registry_path, reg)

    def resolve_adapter(self, ref: str | None) -> str | None:
        if ref is None:
            return None
        if ref.startswith("@"):
            reg = self.registry()
            if ref[1:] not in reg:
                raise KeyError(f"adapter {ref} not trained yet (run its stage first)")
            p = Path(reg[ref[1:]])
            return str(p if p.is_absolute() else (self.run / p).resolve())
        return ref

    def base_model(self) -> str:
        mcfg = self.cfg.get("model", {})
        base = mcfg.get("base", "tiny")
        if base != "tiny":
            return base
        tiny_dir = Path(mcfg.get("tiny_dir", self.run / "tiny_base"))
        if not (tiny_dir / "config.json").exists():
            agent = AgentPolicy(ScriptedBackend(seed=self.seed), AgentConfig.from_dict(self.agent_cfg),
                                semantic=self.semantic)
            env = make_env("carrier_disruption", 1, self.horizon)
            corpus = [m["content"] for d in agent.run_decisions([env]) for m in d.messages]
            build_tiny_model(tiny_dir, corpus=corpus, seed=self.seed)
        return str(tiny_dir)

    def train_cfg(self, section: str):
        from opsagent.rl.trainer import TrainConfig

        t = self.cfg.get("train", {})
        merged = {**t.get("common", {}), **t.get(section, {}), "seed": self.seed}
        return TrainConfig.from_dict(merged)

    def hf_agent(self, adapter: str | None, agent_overrides: dict | None = None, name: str | None = None):
        from opsagent.policies.llm_backends import HFBackend

        bs = int(self.cfg.get("eval", {}).get("gen_batch_size", 16))
        backend = HFBackend(self.base_model(), adapter, name=name, batch_size=bs,
                            dtype=self.cfg.get("train", {}).get("common", {}).get("dtype", "auto"))
        acfg = AgentConfig.from_dict({**self.agent_cfg, **(agent_overrides or {})})
        return AgentPolicy(backend, acfg, semantic=self.semantic if acfg.use_sop else None, name=name), backend

    @staticmethod
    def _free():
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    # ------------------------------------------------------------------ stages
    def stage_teacher_data(self) -> dict:
        from opsagent.rl.data import synthesize_teacher_trajectories

        dcfg = self.cfg.get("data", {})
        ex = synthesize_teacher_trajectories(
            self.train_regimes, int(dcfg.get("teacher_episodes_per_regime", 4)), self.horizon,
            stage_seed(self.seed, "teacher_sft"),
            AgentConfig.from_dict(self.agent_cfg), self.cfg["sim"].get("planner"), float(dcfg.get("state_noise", 0.2)),
            semantic=self.semantic)
        n = write_jsonl(self.run / "data" / "teacher_sft.jsonl", ex)
        out = {"teacher_examples": n}
        api = dcfg.get("api_teacher")
        if api:  # pragma: no cover - requires credentials
            from opsagent.policies.llm_backends import OpenAIBackend
            from opsagent.rl.data import rejection_sample
            from opsagent.rl.rollouts import ScoringConfig, sample_states

            agent = AgentPolicy(OpenAIBackend(api["model"], api.get("base_url")), AgentConfig.from_dict(self.agent_cfg),
                                semantic=self.semantic, name=api["model"])
            states = sample_states(self.train_regimes, int(api.get("n_states", 64)), self.horizon,
                                    stage_seed(self.seed, "api_teacher"))
            kept, _, st = rejection_sample(agent, states, int(api.get("group_size", 4)),
                                           float(api.get("temperature", 0.8)), ScoringConfig.from_dict(self.scoring),
                                           float(api.get("accept_margin", 0.0)))
            write_jsonl(self.run / "data" / "api_teacher_rs.jsonl", kept)
            out["api_teacher"] = st
        return out

    def _sft_examples(self) -> list[dict]:
        ex = read_jsonl(self.run / "data" / "teacher_sft.jsonl")
        api = self.run / "data" / "api_teacher_rs.jsonl"
        if api.exists() and self.cfg.get("data", {}).get("include_api_teacher_in_sft", True):
            ex += read_jsonl(api)
        return ex

    def stage_sft(self) -> dict:
        from opsagent.rl.data import tokenize_sft
        from opsagent.rl.trainer import load_model, train_sft

        cfg = self.train_cfg("sft")
        model, tok, parents = load_model(self.base_model(), None, trainable_lora=True, cfg=cfg)
        data = tokenize_sft(tok, self._sft_examples(), cfg.max_length)
        res = train_sft(model, tok, data, cfg, self.run / "adapters" / "sft", parents)
        self.register("sft", self.run / "adapters" / "sft")
        del model
        self._free()
        return res

    def stage_rft(self) -> dict:
        from opsagent.rl.trainer import train_rft

        cfg = self.train_cfg("rft")
        rcfg = self.cfg.get("train", {}).get("rft", {})
        res = train_rft(self.base_model(), self.resolve_adapter(rcfg.get("init", "@sft")), cfg, self.agent_cfg,
                        self.scoring, self.train_regimes, self.horizon, self.run / "adapters" / "rft",
                        int(rcfg.get("n_states", 32)), semantic=self.semantic)
        if res["final_adapter"]:
            self.register("rft", res["final_adapter"])
        self._free()
        return res

    def stage_preference_data(self) -> dict:
        from opsagent.rl.data import preference_pairs
        from opsagent.rl.rollouts import ScoringConfig, group_stats, sample_groups, sample_states

        pcfg = self.cfg.get("train", {}).get("preference_data", {})
        from opsagent.policies.llm_backends import maybe_mix

        agent, backend = self.hf_agent(self.resolve_adapter(pcfg.get("policy", "@sft")), name="pref_sampler")
        mix = float(pcfg.get("exploration_mix", 0.0))
        if mix > 0:
            log.warning("preference_data.exploration_mix=%.2f: pairs include OFF-POLICY scripted turns", mix)
        agent.backend = maybe_mix(backend, mix, stage_seed(self.seed, "preference_mix"))
        states = sample_states(self.train_regimes, int(pcfg.get("n_states", 32)), self.horizon,
                               stage_seed(self.seed, "preference_data"))
        groups = sample_groups(agent, states, int(pcfg.get("group_size", 4)), float(pcfg.get("temperature", 1.0)),
                               ScoringConfig.from_dict(self.scoring), int(self.agent_cfg.get("max_new_tokens", 160)))
        pairs = preference_pairs(groups, float(pcfg.get("margin", 0.25)))
        write_jsonl(self.run / "data" / "preference_pairs.jsonl", pairs)
        del agent
        self._free()
        return {"n_pairs": len(pairs), **group_stats(groups)}

    def _stage_pref(self, kind: str) -> dict:
        from opsagent.rl.trainer import load_model, train_preference

        cfg = self.train_cfg(kind)
        cfg.pref_loss = kind
        pairs = read_jsonl(self.run / "data" / "preference_pairs.jsonl")
        if not pairs:
            log.warning("no preference pairs; skipping %s", kind)
            return {"skipped": "no pairs"}
        init = self.resolve_adapter(self.cfg.get("train", {}).get(kind, {}).get("init", "@sft"))
        model, tok, parents = load_model(self.base_model(), init, trainable_lora=True, cfg=cfg)
        res = train_preference(model, tok, pairs, cfg, self.run / "adapters" / kind, parents)
        self.register(kind, self.run / "adapters" / kind)
        del model
        self._free()
        return res

    def stage_dpo(self) -> dict:
        return self._stage_pref("dpo")

    def stage_ipo(self) -> dict:
        return self._stage_pref("ipo")

    def stage_grpo(self) -> dict:
        from opsagent.rl.trainer import load_model, train_grpo

        cfg = self.train_cfg("grpo")
        init = self.resolve_adapter(self.cfg.get("train", {}).get("grpo", {}).get("init", "@sft"))
        model, tok, parents = load_model(self.base_model(), init, trainable_lora=True, cfg=cfg)
        res = train_grpo(model, tok, cfg, self.agent_cfg, self.scoring, self.train_regimes, self.horizon,
                         self.run / "adapters" / "grpo", parents, semantic=self.semantic)
        self.register("grpo", self.run / "adapters" / "grpo")
        del model
        self._free()
        return res

    # ------------------------------------------------------------------ evaluation helpers
    def eval_seeds(self, regime: str, n: int) -> list[int]:
        off = int(self.cfg["eval"].get("seed_offset", 900_000))
        base = stage_seed(self.seed, "eval", off)  # disjoint from every training / OPE stage by construction
        return [regime_seed(regime, base, i) for i in range(n)]

    REFERENCE_VERSION = 3  # bump when simulator / policy semantics that affect reference returns change

    def reference_fingerprint(self) -> dict:
        """Everything the cached planner / random returns depend on (besides regime and episode seed)."""
        planner = {"n_candidates": 8, "n_rollouts": 2, **(self.cfg["sim"].get("planner") or {})}
        return {"version": self.REFERENCE_VERSION, "horizon": self.horizon, "planner": planner,
                "random_seed": self.seed, "invalid_policy": self.invalid_policy}

    def reference(self, regimes: list[str], n: int) -> dict:
        """Planner and random returns per (regime, seed); cache is keyed by a config fingerprint.

        ``random`` is a stateless policy (see ``RandomPolicy``), so its cached return equals the return it
        gets when evaluated as a baseline and its normalized score is exactly 0. A cache written under a
        different fingerprint (or by the legacy stateful implementation, which has no fingerprint) is
        never reused: it is moved aside to ``reference.stale.json`` and recomputed.
        """
        from opsagent.eval.runner import run_episodes

        path = self.run / "eval" / "reference.json"
        fp = self.reference_fingerprint()
        cache: dict[tuple[str, str], dict] = {}
        if path.exists():
            raw = read_json(path)
            if isinstance(raw, dict) and raw.get("fingerprint") == fp:
                cache = {tuple(k.split("|")): v for k, v in raw["entries"].items()}
            else:
                log.warning("reference.json fingerprint mismatch / legacy format: recomputing (old file kept as "
                            "reference.stale.json)")
                path.replace(path.with_name("reference.stale.json"))
        out = {}
        planner = make_baseline("rollout_planner", planner_cfg=self.cfg["sim"].get("planner"))
        rand = make_baseline("random", seed=self.seed)
        for r in regimes:
            seeds = self.eval_seeds(r, n)
            missing = [s for s in seeds if (r, str(s)) not in cache]
            if missing:
                jp, _ = run_episodes(planner, r, missing, self.horizon)
                jr, _ = run_episodes(rand, r, missing, self.horizon)
                for a, b in zip(jp, jr):
                    cache[(r, str(a["seed"]))] = {"planner": a["return"], "random": b["return"]}
            for s in seeds:
                out[(r, s)] = cache[(r, str(s))]
        write_json(path, {"fingerprint": fp, "entries": {f"{k[0]}|{k[1]}": v for k, v in cache.items()}})
        return out

    def _norm_scores(self, adapter: str | None, regimes: list[str], n: int, agent_overrides: dict | None = None
                     ) -> dict[str, float]:
        from opsagent.eval.runner import add_reference_metrics, run_episodes

        ref = self.reference(regimes, n)
        agent, _ = self.hf_agent(adapter, agent_overrides, name="cl_eval")
        out = {}
        for r in regimes:
            eps, _ = run_episodes(agent, r, self.eval_seeds(r, n), self.horizon)
            add_reference_metrics(eps, ref)
            out[r] = float(np.nanmean([e.get("normalized_score", np.nan) for e in eps]))
        del agent
        self._free()
        return out

    def stage_continual(self) -> dict:
        from opsagent.rl.continual import run_continual
        from opsagent.rl.data import synthesize_teacher_trajectories

        c = self.cfg.get("train", {}).get("continual", {})
        stages = list(c.get("stages", ["normal", "peak", "carrier_disruption"]))
        data = {r: synthesize_teacher_trajectories([r], int(c.get("episodes_per_regime", 4)), self.horizon,
                                                   stage_seed(self.seed, "continual_teacher", j),
                                                   AgentConfig.from_dict(self.agent_cfg),
                                                   self.cfg["sim"].get("planner"), semantic=self.semantic)
                for j, r in enumerate(stages)}
        n_eval = int(c.get("eval_episodes", 8))
        res = run_continual(self.base_model(), stages, data, self.train_cfg("continual"),
                            list(c.get("strategies", ["sequential", "replay", "joint"])),
                            float(c.get("replay_ratio", 0.5)), lambda a: self._norm_scores(a, stages, n_eval),
                            self.run / "adapters" / "continual")
        write_json(self.run / "continual" / "results.json", res)
        return {k: {kk: vv for kk, vv in v.items() if kk != "matrix"} for k, v in res.items()}

    def stage_evaluate(self) -> dict:
        from opsagent.eval.runner import add_reference_metrics, paired_comparisons, run_episodes, summarize
        from opsagent.policies.multi_agent import MultiAgentPolicy

        ecfg = self.cfg["eval"]
        regimes = list(ecfg["regimes"])
        n = int(ecfg.get("episodes", 20))
        ref = self.reference(regimes, n)
        record_for = set(self.cfg.get("judge", {}).get("policies", []))
        episodes, steps = [], []
        skipped: list[str] = []

        def run(policy):
            for r in regimes:
                t0 = time.time()
                eps, st = run_episodes(policy, r, self.eval_seeds(r, n), self.horizon,
                                       record_steps=policy.name in record_for)
                add_reference_metrics(eps, ref)
                episodes.extend(eps)
                steps.extend(st)
                log.info("eval %-24s %-20s norm=%.3f (%.1fs)", policy.name, r,
                         np.nanmean([e.get("normalized_score", np.nan) for e in eps]), time.time() - t0)

        for b in ecfg.get("baselines", []):
            run(make_baseline(b, seed=self.seed, planner_cfg=self.cfg["sim"].get("planner")))
        for cond in ecfg.get("llm_conditions", []):
            try:
                adapter = self.resolve_adapter(cond.get("adapter"))
            except KeyError as exc:
                log.warning("skipping %s: %s", cond["name"], exc)
                skipped.append(cond["name"])
                continue
            agent, backend = self.hf_agent(adapter, cond.get("agent"), name=cond["name"])
            policy = MultiAgentPolicy(backend, agent.cfg, name=cond["name"]) if cond.get("multi_agent") else agent
            run(policy)
            del agent, backend, policy
            self._free()
        for cond in ecfg.get("api_conditions", []):  # pragma: no cover - requires credentials
            from opsagent.policies.llm_backends import OpenAIBackend

            backend = OpenAIBackend(cond["model"], cond.get("base_url"), name=cond["name"])
            acfg = AgentConfig.from_dict({**self.agent_cfg, **cond.get("agent", {})})
            agent = AgentPolicy(backend, acfg, semantic=self.semantic if acfg.use_sop else None, name=cond["name"])
            run(MultiAgentPolicy(backend, acfg, name=cond["name"]) if cond.get("multi_agent") else agent)
        write_jsonl(self.run / "eval" / "episodes.jsonl", episodes)
        write_jsonl(self.run / "eval" / "steps.jsonl", steps)
        summary = summarize(episodes)
        paired = []
        for b in ecfg.get("paired_baselines", ["deadline_greedy"]):
            paired += paired_comparisons(episodes, b, "return")
        write_json(self.run / "eval" / "summary.json", summary)
        write_json(self.run / "eval" / "paired.json", paired)
        return {"n_episodes": len(episodes), "n_steps_recorded": len(steps), "skipped_conditions": skipped}

    def stage_reflexion(self) -> dict:
        from opsagent.eval.runner import add_reference_metrics, run_episodes
        from opsagent.memory.store import EpisodicMemory
        from opsagent.policies.multi_agent import ReflexionPolicy

        rc = self.cfg.get("reflexion", {})
        regimes = list(rc.get("regimes", ["carrier_disruption"]))
        n = int(rc.get("episodes", 10))
        ref = self.reference(regimes, n)
        results = {}
        for r in regimes:
            seeds = self.eval_seeds(r, n)
            curves = {}
            for cond in ("no_memory", "reflexion"):
                agent, backend = self.hf_agent(self.resolve_adapter(rc.get("adapter")), name=f"reflexion_{cond}")
                policy: Any = agent
                if cond == "reflexion":
                    agent.episodic = EpisodicMemory()
                    agent.cfg.inject_reflections = int(rc.get("k", 2))
                    policy = ReflexionPolicy(agent, temperature=0.0)
                scores = []
                for s in seeds:  # sequential episodes: memory accumulates across them
                    eps, _ = run_episodes(policy, r, [s], self.horizon)
                    add_reference_metrics(eps, ref)
                    scores.append(eps[0].get("normalized_score", float("nan")))
                curves[cond] = scores
                if cond == "reflexion":
                    write_jsonl(self.run / "reflexion" / f"lessons_{r}.jsonl",
                                [{"lesson": t} for t in policy.lessons])
                del agent, backend, policy
                self._free()
            from opsagent.eval.stats import paired_bootstrap_diff

            half = len(seeds) // 2
            results[r] = {"curves": curves,
                          "second_half_diff": paired_bootstrap_diff(curves["reflexion"][half:],
                                                                    curves["no_memory"][half:])}
        write_json(self.run / "reflexion" / "results.json", results)
        return {r: v["second_half_diff"] for r, v in results.items()}

    def stage_ope(self) -> dict:
        from opsagent.eval.runner import run_episodes
        from opsagent.ope.core import (
            TARGETS,
            FQIPolicy,
            add_feature_target,
            behaviour_policy,
            collect_logged_data,
            effective_sample_size,
            fit_fqe,
            fit_fqi,
            llm_target,
            online_value,
            ope_estimates,
            softmax,
        )

        oc = self.cfg.get("ope", {})
        k = int(oc.get("k", 8))
        out = {}
        backend = None
        targets = dict(TARGETS)
        if oc.get("llm_target", False):
            agent, backend = self.hf_agent(self.resolve_adapter(oc.get("llm_adapter")), name="ope_llm")
            targets["llm"] = llm_target(backend, float(oc.get("llm_tau", 1.0)))
        beh = behaviour_policy(float(oc.get("behaviour", {}).get("tau", 4.0)),
                               float(oc.get("behaviour", {}).get("eps", 0.2)))
        for regime in oc.get("regimes", ["normal"]):
            logged = collect_logged_data(regime, int(oc.get("n_logged", 200)), self.horizon, self.seed + 555, k, beh,
                                         targets)
            fqi = fit_fqi(logged, self.horizon, self.seed)
            tau_fqi = float(oc.get("fqi_tau", 50.0))
            add_feature_target(logged, "fqi_soft", lambda f, m=fqi, t=tau_fqi: softmax(m.predict(f) / t))
            truth_seeds = [regime_seed(regime, self.seed + 777, i) for i in range(int(oc.get("n_truth", 200)))]
            truth = {}
            from opsagent.ope.core import fqi_prob_fn

            fns = {**targets, "fqi_soft": fqi_prob_fn(fqi, tau_fqi)}
            for name, fn in fns.items():
                n_truth = len(truth_seeds) if name != "llm" else int(oc.get("n_truth_llm", 30))
                truth[name] = float(online_value(fn, regime, truth_seeds[:n_truth], self.horizon, k).mean())
            rows = []
            for name in fns:
                q = fit_fqe(logged, name, self.horizon, self.seed)
                res = ope_estimates(logged, name, q)
                rows.append({"target": name, "truth": truth[name], "ess": effective_sample_size(logged, name),
                             **{f"est_{k_}": v for k_, v in res.estimates.items()},
                             **{f"abs_err_{k_}": abs(v - truth[name]) for k_, v in res.estimates.items()
                                if k_ != "behaviour_mean"}})
            from scipy.stats import spearmanr

            rank = {}
            for est in ("IS", "WIS", "PDIS", "WPDIS", "DM", "DR"):
                xs = [r_[f"est_{est}"] for r_ in rows]
                ys = [r_["truth"] for r_ in rows]
                rank[est] = {"spearman": float(spearmanr(xs, ys).statistic) if len(rows) > 2 else float("nan"),
                             "top1_correct": bool(int(np.argmax(xs)) == int(np.argmax(ys)))}
            # offline RL: greedy FQI policy evaluated online on held-out seeds
            n_on = int(oc.get("n_online_eval", 50))
            on_seeds = self.eval_seeds(regime, n_on)
            fqi_eps, _ = run_episodes(FQIPolicy(fqi, k), regime, on_seeds, self.horizon)
            dg_eps, _ = run_episodes(make_baseline("deadline_greedy"), regime, on_seeds, self.horizon)
            out[regime] = {"targets": rows, "ranking": rank,
                           "behaviour_value": float(np.mean([sum(s["reward"] for s in ep) for ep in logged])),
                           "fqi_greedy_online_return": float(np.mean([e["return"] for e in fqi_eps])),
                           "deadline_greedy_online_return": float(np.mean([e["return"] for e in dg_eps]))}
        if backend is not None:
            del backend
            self._free()
        write_json(self.run / "ope" / "results.json", out)
        return {r: {"ranking": v["ranking"], "fqi_vs_greedy": v["fqi_greedy_online_return"] -
                    v["deadline_greedy_online_return"]} for r, v in out.items()}

    def stage_judge(self) -> dict:
        from opsagent.eval.judge import Judge, validate_judge
        from opsagent.policies.heuristics import RolloutPlanner

        jc = self.cfg.get("judge", {})
        steps = read_jsonl(self.run / "eval" / "steps.jsonl") if (self.run / "eval" / "steps.jsonl").exists() else []
        if not steps:
            return {"skipped": "no recorded steps (run evaluate with judge.policies)"}
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(steps), size=min(len(steps), int(jc.get("n_steps", 200))), replace=False)
        sample = [steps[i] for i in sorted(idx)]
        # simulator-grounded advantage: replay the episode prefix (deterministic under CRN) and compare with planner
        by_ep: dict[tuple, list[dict]] = {}
        for s in steps:
            by_ep.setdefault((s["policy"], s["regime"], s["seed"]), []).append(s)
        planner = RolloutPlanner(**{"n_candidates": 8, "n_rollouts": 2, **(self.cfg["sim"].get("planner") or {})})
        for s in sample:
            env = make_env(s["regime"], s["seed"], self.horizon)
            for prev in sorted(by_ep[(s["policy"], s["regime"], s["seed"])], key=lambda x: x["hour"]):
                if prev["hour"] >= s["hour"]:
                    break
                env.step(prev["allocation"])
            best, _, _ = planner.plan(env)
            q = estimate_q(env, [s["allocation"], best], int(self.scoring.get("n_rollouts", 2)), crn_seed=99)
            s["advantage"] = float(q[0] - q[1])
        backend_name = jc.get("backend", "heuristic")
        backend = None
        if backend_name == "base":
            _, backend = self.hf_agent(None, name="judge_base")
        elif backend_name.startswith("api:"):  # pragma: no cover
            from opsagent.policies.llm_backends import OpenAIBackend

            backend = OpenAIBackend(backend_name[4:])
        out = {}
        for mode in jc.get("modes", ["rationale_only", "grounded"]):
            scores = Judge(backend, mode).score(sample)
            out[mode] = validate_judge(sample, scores, float(jc.get("bad_delta", 50.0)))
            write_jsonl(self.run / "judge" / f"scores_{mode}.jsonl",
                        [{"policy": s["policy"], "regime": s["regime"], "seed": s["seed"], "hour": s["hour"],
                          "advantage": s["advantage"], "score": sc} for s, sc in zip(sample, scores)])
        write_json(self.run / "judge" / "validation.json", out)
        return {m: {k: v for k, v in r.items() if k in ("parse_rate", "spearman", "auroc_bad_decision")}
                for m, r in out.items()}

    def stage_report(self) -> dict:
        from opsagent.eval.report import build_report

        return build_report(self.run)

    # ------------------------------------------------------------------ driver
    STAGES = ("teacher_data", "sft", "rft", "preference_data", "dpo", "ipo", "grpo", "continual", "evaluate",
              "reflexion", "ope", "judge", "report")

    def _shrink_batches(self) -> None:
        """Halve generation / training batch sizes after an out-of-memory error."""
        ev = self.cfg.setdefault("eval", {})
        ev["gen_batch_size"] = max(1, int(ev.get("gen_batch_size", 16)) // 2)
        tr = self.cfg.setdefault("train", {})
        com = tr.setdefault("common", {})
        bs = int(com.get("batch_size", 4))
        if bs > 1:
            com["batch_size"] = bs // 2
            com["grad_accum"] = int(com.get("grad_accum", 1)) * 2
        g = tr.setdefault("grpo", {})
        g["micro_batch"] = max(1, int(g.get("micro_batch", 8)) // 2)
        log.warning("OOM back-off: gen_batch_size=%s batch_size=%s grad_accum=%s grpo.micro_batch=%s",
                    ev["gen_batch_size"], com.get("batch_size"), com.get("grad_accum"), g["micro_batch"])

    @staticmethod
    def _is_oom(exc: BaseException) -> bool:
        msg = str(exc).lower()
        return "out of memory" in msg or "outofmemory" in type(exc).__name__.lower() or "mps backend out of memory" in msg

    def run_stages(self, stages: list[str] | None = None, force: bool = False, continue_on_error: bool = False,
                   max_oom_retries: int = 3) -> dict:
        """Run stages; completed stages (status ok) are skipped unless ``force`` (resumable)."""
        import traceback

        stages = stages or list(self.cfg.get("stages", self.STAGES))
        status_path = self.run / "status.json"
        status = read_json(status_path) if status_path.exists() else {}
        for st in stages:
            if st not in self.STAGES:
                raise ValueError(f"unknown stage {st!r}")
            if not force and status.get(st, {}).get("ok"):
                log.info("=== stage: %s (already complete, skipping) ===", st)
                continue
            attempt = 0
            while True:
                log.info("=== stage: %s (attempt %d) ===", st, attempt + 1)
                t0 = time.time()
                try:
                    res = getattr(self, f"stage_{st}")()
                    status[st] = {"ok": True, "seconds": round(time.time() - t0, 1), "attempts": attempt + 1,
                                  "result": res}
                    break
                except Exception as exc:  # noqa: BLE001 - recorded and reported
                    self._free()
                    if self._is_oom(exc) and attempt < max_oom_retries:
                        attempt += 1
                        self._shrink_batches()
                        continue
                    status[st] = {"ok": False, "seconds": round(time.time() - t0, 1), "attempts": attempt + 1,
                                  "error": repr(exc)[:600], "traceback": traceback.format_exc()[-5000:]}
                    write_json(status_path, status)
                    log.error("stage %s FAILED: %r", st, exc)
                    if not continue_on_error:
                        raise
                    break
            write_json(status_path, status)
        return status


__all__ = ["Pipeline", "deadline_greedy_plan"]
