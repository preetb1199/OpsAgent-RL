"""Tool-using LLM operations agent (ReAct-style JSON protocol).

Each operating hour is one *decision step*: the agent receives the partial observation,
may call up to ``tool_budget`` read-only tools, and must commit an allocation. Many
environments are processed in lock-step so generation is batched across episodes (for
evaluation) or across group samples (for GRPO / rejection sampling).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from opsagent.memory.store import EpisodicMemory, SemanticMemory
from opsagent.policies.heuristics import Decision, Policy
from opsagent.sim.actions import fail_closed_allocation, validate_allocation
from opsagent.sim.fulfillment import PROCESSES, FulfillmentEnv
from opsagent.tools.parsing import parse_turn
from opsagent.tools.registry import ToolContext, available_tools, describe_tools, execute_tool

SYSTEM_TEMPLATE = """You are an operations decision agent for a fulfillment center. Every hour you set the labor \
allocation across the processes receive, stow (inbound) and pick, pack, ship (outbound).
Objectives: ship outbound units before their carrier pull time (CPT) - a missed unit costs 3x a shipped unit; \
keep inbound backlog low; avoid unnecessary labor moves (a moved worker loses 25% productivity for the hour \
and each move has a cost). A unit needs one hour at each outbound stage.
Tools:
{tools}
Respond with exactly ONE JSON object per turn and nothing else:
{{"thought": "<brief reasoning>", "tool": "<tool name>", "args": {{...}}}} to call a tool, or
{{"thought": "<brief reasoning>", "allocation": {{"receive": int, "stow": int, "pick": int, "pack": int, "ship": int}}}} \
to commit. Allocation values are non-negative integers summing to at most the available headcount. \
You may call at most {budget} tools per hour.{few_shot}"""

FEW_SHOT = """
Example:
{"thought": "Check which CPT is most at risk.", "tool": "get_cpt_status", "args": {}}
TOOL_RESULT get_cpt_status: [{"cpt":"10:00","hours_left":3,"pick":640,"pack":210,"ship":90}]
{"thought": "640 units must be picked this hour for the 10:00 CPT; staff pick and pack, keep some inbound.", \
"allocation": {"receive": 6, "stow": 8, "pick": 8, "pack": 10, "ship": 4}}"""

NO_TOOLS_SYSTEM = """You are an operations decision agent for a fulfillment center. Every hour you set the labor \
allocation across receive, stow (inbound) and pick, pack, ship (outbound). Ship outbound units before their \
carrier pull time (missed units cost 3x), keep inbound backlog low, avoid unnecessary labor moves.
Respond with exactly ONE JSON object: {"thought": "<brief reasoning>", "allocation": {"receive": int, "stow": int, \
"pick": int, "pack": int, "ship": int}} with non-negative integers summing to at most the available headcount."""

TOOL_PREFIX = "TOOL_RESULT"


@dataclass
class AgentConfig:
    tools_enabled: bool = True
    tools: list[str] | None = None  # allow-list; None = all tools available given memory flags
    tool_budget: int = 3
    temperature: float = 0.0
    max_new_tokens: int = 160
    use_sop: bool = False
    use_episodic_tool: bool = False
    inject_reflections: int = 0
    few_shot: bool = False
    # Executed when the model's output is not a valid allocation: "zero" (fail closed) | "keep_previous" (legacy).
    invalid_policy: str = "zero"

    @classmethod
    def from_dict(cls, d: dict | None) -> AgentConfig:
        d = dict(d or {})
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class _Slot:
    conv: list[dict]
    ctx: ToolContext
    start: int
    n_calls: int = 0
    n_errors: int = 0
    format_errors: int = 0
    done: bool = False
    decision: Decision | None = None
    tools_used: list[str] = field(default_factory=list)


class AgentPolicy(Policy):
    def __init__(self, backend, cfg: AgentConfig | None = None, semantic: SemanticMemory | None = None,
                 episodic: EpisodicMemory | None = None, name: str | None = None):
        self.backend = backend
        self.cfg = cfg or AgentConfig()
        self.semantic = semantic if self.cfg.use_sop else None
        self.episodic = episodic
        self.name = name or getattr(backend, "name", "agent")
        specs = available_tools(semantic=self.semantic is not None,
                                episodic=self.episodic is not None and self.cfg.use_episodic_tool,
                                enabled=self.cfg.tools) if self.cfg.tools_enabled else []
        self.allowed = {s.name for s in specs}
        if self.cfg.tools_enabled:
            self.system = SYSTEM_TEMPLATE.format(tools=describe_tools(specs), budget=self.cfg.tool_budget,
                                                 few_shot=FEW_SHOT if self.cfg.few_shot else "")
        else:
            self.system = NO_TOOLS_SYSTEM

    # ------------------------------------------------------------------ prompts
    def observation_text(self, env: FulfillmentEnv) -> str:
        return "Current state: " + json.dumps(env.observe(), separators=(",", ":"))

    def build_messages(self, env: FulfillmentEnv) -> list[dict]:
        user = self.observation_text(env)
        if self.cfg.inject_reflections and self.episodic is not None and len(self.episodic):
            hits = self.episodic.search(situation_key(env), k=self.cfg.inject_reflections)
            if hits:
                user += "\nLessons from previous shifts:\n" + "\n".join(f"- {h['text']}" for h in hits)
        if not self.cfg.tools_enabled:
            user += "\nCPT status: " + json.dumps(env.cpt_status(), separators=(",", ":"))
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user}]

    # ------------------------------------------------------------------ decision loop
    def run_decisions(self, envs: list[FulfillmentEnv], temperature: float | None = None,
                      max_new_tokens: int | None = None, user_suffixes: list[str] | None = None) -> list[Decision]:
        temp = self.cfg.temperature if temperature is None else temperature
        mnt = max_new_tokens or self.cfg.max_new_tokens
        slots = []
        for j, e in enumerate(envs):
            conv = self.build_messages(e)
            if user_suffixes is not None and user_suffixes[j]:
                conv[-1] = {"role": "user", "content": conv[-1]["content"] + "\n" + user_suffixes[j]}
            slots.append(_Slot(conv=conv, ctx=ToolContext(env=e, semantic=self.semantic, episodic=self.episodic),
                               start=len(conv)))
        max_turns = (self.cfg.tool_budget if self.cfg.tools_enabled else 0) + 2
        for _ in range(max_turns):
            active = [s for s in slots if not s.done]
            if not active:
                break
            contexts = [{"env": s.ctx.env, "allowed": sorted(self.allowed), "tool_budget": self.cfg.tool_budget,
                         "start": s.start, "task": "act"} for s in active]
            texts = self.backend.generate_batch([s.conv for s in active], temperature=temp, max_new_tokens=mnt,
                                                contexts=contexts)
            for s, text in zip(active, texts):
                self._advance(s, (text or "").strip())
        for s in slots:
            if not s.done:
                self._finalize(s, None, "no allocation committed within the turn limit")
        return [s.decision for s in slots]  # type: ignore[misc]

    def act_batch(self, envs: list[FulfillmentEnv]) -> list[Decision]:
        return self.run_decisions(envs)

    def _advance(self, s: _Slot, text: str) -> None:
        s.conv.append({"role": "assistant", "content": text})
        p = parse_turn(text)
        if p.kind == "final":
            self._finalize(s, p.allocation, None, thought=p.thought)
        elif p.kind == "tool" and self.cfg.tools_enabled:
            if s.n_calls >= self.cfg.tool_budget:
                s.n_errors += 1
                s.conv.append({"role": "user", "content": "Tool budget exhausted. Respond now with your final "
                                                          "allocation JSON."})
                return
            result, ok = execute_tool(p.tool, p.args, s.ctx, self.allowed)
            s.n_calls += 1
            s.tools_used.append(p.tool)
            if not ok:
                s.n_errors += 1
            s.conv.append({"role": "user", "content": f"{TOOL_PREFIX} {p.tool}: {result}"})
        else:
            s.format_errors += 1
            err = p.error or "tools are disabled"
            s.conv.append({"role": "user", "content": f"FORMAT_ERROR: {err}. Respond with exactly one JSON object "
                                                      f"following the protocol."})

    def _finalize(self, s: _Slot, raw_alloc, reason: str | None, thought: str = "") -> None:
        env = s.ctx.env
        alloc, ok, why = validate_allocation(raw_alloc, env.headcount,
                                             fallback=fail_closed_allocation(env, self.cfg.invalid_policy))
        if reason is not None:
            ok, why = False, reason
        alerts = env.active_alerts()
        s.decision = Decision(
            allocation=alloc, valid=ok, n_tool_calls=s.n_calls, n_tool_errors=s.n_errors,
            tools_used=list(s.tools_used), messages=s.conv,
            meta={"format_errors": s.format_errors, "invalid_reason": None if ok else why, "thought": thought,
                  "alerts_active": bool(alerts), "alerts_checked": "get_alerts" in s.tools_used},
        )
        s.done = True


def situation_key(env: FulfillmentEnv) -> str:
    """Short natural-language description of the situation used as a memory key."""
    obs = env.observe()
    q = obs["queues"]
    alerts = env.active_alerts()
    return (f"shift hour {env.t} headcount {env.headcount} pick {q['pick']} pack {q['pack']} "
            f"ship {q['ship']} inbound {q['receive'] + q['stow']} alerts: {'; '.join(alerts) if alerts else 'none'}")


__all__ = ["AgentConfig", "AgentPolicy", "SYSTEM_TEMPLATE", "TOOL_PREFIX", "situation_key", "PROCESSES"]
