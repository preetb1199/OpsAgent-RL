"""Multi-agent orchestration and Reflexion-style verbal reinforcement learning.

MultiAgentPolicy
    Outbound specialist (pick/pack/ship; CPT, alert and rate tools) and inbound specialist
    (receive/stow; forecast and rate tools) each propose staffing for their processes;
    an orchestrator agent (no tools) reconciles the proposals under the headcount limit.

ReflexionPolicy
    Wraps a tool-using agent with episodic memory. After each episode the backend writes a
    verbal lesson from the episode summary; lessons are retrieved by situation similarity
    and injected into future prompts. No weights change: improvement across episodes is
    "verbal" reinforcement learning (Shinn et al., 2023).
"""
from __future__ import annotations

import json

from opsagent.memory.store import EpisodicMemory
from opsagent.policies.agent import AgentConfig, AgentPolicy, situation_key
from opsagent.policies.heuristics import Decision, Policy
from opsagent.sim.fulfillment import INBOUND, OUTBOUND, FulfillmentEnv

OUTBOUND_ROLE = ("\nRole: you are the OUTBOUND specialist. Propose staffing ONLY for pick, pack and ship "
                 "(\"allocation\" with those three keys), using the minimum headcount that protects upcoming CPTs.")
INBOUND_ROLE = ("\nRole: you are the INBOUND specialist. Propose staffing ONLY for receive and stow "
                "(\"allocation\" with those two keys) to control inbound backlog.")
ORCH_SUFFIX = ("Specialist proposals (may exceed headcount when combined):\n{proposals}\nAs the orchestrator, "
               "reconcile them into one final allocation. Outbound CPT risk takes priority over inbound backlog.")


class MultiAgentPolicy(Policy):
    def __init__(self, backend, cfg: AgentConfig | None = None, name: str = "multi_agent"):
        base = cfg or AgentConfig()
        out_cfg = AgentConfig(**{**base.__dict__, "tools": ["get_cpt_status", "get_alerts", "get_process_rates"]})
        in_cfg = AgentConfig(**{**base.__dict__, "tools": ["get_forecast", "get_process_rates"],
                                "tool_budget": min(2, base.tool_budget)})
        orch_cfg = AgentConfig(**{**base.__dict__, "tools_enabled": False})
        self.outbound = AgentPolicy(backend, out_cfg, name="outbound_specialist")
        self.outbound.system += OUTBOUND_ROLE
        self.inbound = AgentPolicy(backend, in_cfg, name="inbound_specialist")
        self.inbound.system += INBOUND_ROLE
        self.orchestrator = AgentPolicy(backend, orch_cfg, name="orchestrator")
        self.name = name

    def act_batch(self, envs: list[FulfillmentEnv]) -> list[Decision]:
        out_d = self.outbound.run_decisions(envs)
        in_d = self.inbound.run_decisions(envs)
        suffixes = []
        for od, idd in zip(out_d, in_d):
            props = {
                "outbound": {"request": {p: od.allocation[p] for p in OUTBOUND}, "reason": od.meta.get("thought", "")},
                "inbound": {"request": {p: idd.allocation[p] for p in INBOUND}, "reason": idd.meta.get("thought", "")},
            }
            suffixes.append(ORCH_SUFFIX.format(proposals=json.dumps(props)))
        fin = self.orchestrator.run_decisions(envs, user_suffixes=suffixes)
        out = []
        for od, idd, fd in zip(out_d, in_d, fin):
            fd.n_tool_calls += od.n_tool_calls + idd.n_tool_calls
            fd.n_tool_errors += od.n_tool_errors + idd.n_tool_errors
            fd.tools_used = od.tools_used + idd.tools_used
            fd.meta["alerts_checked"] = "get_alerts" in fd.tools_used
            fd.meta["specialist_valid"] = bool(od.valid and idd.valid)
            out.append(fd)
        return out


# ====================================================================== Reflexion
REFLECT_SYSTEM = ("You review a completed fulfillment-center shift and write ONE concise, actionable lesson "
                  "(max 40 words) that would have reduced missed CPT units or unnecessary labor moves. "
                  "Reply with the lesson text only.")


def episode_summary(env: FulfillmentEnv) -> str:
    lines = []
    for h in env.history:
        a = h["allocation"]
        lines.append(f"{6 + h['hour']:02d}:00 alloc pick/pack/ship={a['pick']}/{a['pack']}/{a['ship']} "
                     f"recv/stow={a['receive']}/{a['stow']} shipped={h['shipped']} missed={h['missed']} "
                     f"moved={h['moved']}")
    alerts = env.active_alerts()
    lines.append(f"Totals: shipped={env.cum['shipped']} missed={env.cum['missed']} moved={env.cum['moved']}; "
                 f"alerts: {'; '.join(alerts) if alerts else 'none'}")
    return "\n".join(lines)


def rule_based_lesson(env: FulfillmentEnv) -> str:
    if not env.history:
        return "No decisions recorded."
    worst = max(env.history, key=lambda h: h["missed"])
    if worst["missed"] == 0:
        return "No CPT misses; keep staffing stable and avoid unnecessary moves."
    h = worst["hour"]
    early = env.history[max(0, h - 2)]["allocation"]
    return (f"{worst['missed']} units missed at {6 + h + 1:02d}:00; two hours earlier pick/pack were "
            f"{early['pick']}/{early['pack']}. Shift inbound labor to pick and pack 2-3 hours before each CPT.")


class ReflexionPolicy(Policy):
    def __init__(self, agent: AgentPolicy, reflect_backend=None, temperature: float = 0.0, name: str | None = None):
        if agent.episodic is None:
            agent.episodic = EpisodicMemory()
        if agent.cfg.inject_reflections <= 0:
            agent.cfg.inject_reflections = 2
        self.agent = agent
        self.reflect_backend = reflect_backend or agent.backend
        self.temperature = temperature
        self.name = name or f"{agent.name}+reflexion"
        self.lessons: list[str] = []

    def act_batch(self, envs):
        return self.agent.act_batch(envs)

    def on_episode_end(self, envs: list[FulfillmentEnv]) -> None:
        convs = [[{"role": "system", "content": REFLECT_SYSTEM}, {"role": "user", "content": episode_summary(e)}]
                 for e in envs]
        ctxs = [{"env": e, "task": "reflect", "fallback_text": rule_based_lesson(e)} for e in envs]
        texts = self.reflect_backend.generate_batch(convs, temperature=self.temperature, max_new_tokens=80,
                                                    contexts=ctxs)
        for e, t in zip(envs, texts):
            lesson = (t or "").strip().splitlines()[0][:300] if (t or "").strip() else rule_based_lesson(e)
            worst = max(e.history, key=lambda h: h["missed"]) if e.history else None
            self.agent.episodic.add_episode(situation_key(e), lesson,
                                            {"missed": int(e.cum["missed"]), "return": float(e.cum["reward"]),
                                             "worst_hour": None if worst is None else int(worst["hour"])})
            self.lessons.append(lesson)


__all__ = ["MultiAgentPolicy", "ReflexionPolicy", "episode_summary", "rule_based_lesson"]
