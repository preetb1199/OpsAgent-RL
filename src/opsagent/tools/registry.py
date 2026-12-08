"""Tool registry for the operations agent.

Tools are pure read-only functions of the simulator state (plus memory stores). Model
outputs are never executed as code: a tool call is a JSON object whose name is looked
up in a fixed allow-list and whose arguments are type-checked before dispatch.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from opsagent.sim.actions import validate_allocation

if TYPE_CHECKING:  # pragma: no cover
    from opsagent.memory.store import EpisodicMemory, SemanticMemory
    from opsagent.sim.fulfillment import FulfillmentEnv


@dataclass
class ToolSpec:
    name: str
    description: str
    args: dict[str, str]
    fn: Callable[..., Any]
    requires: str | None = None  # "semantic" | "episodic" | None


@dataclass
class ToolContext:
    env: FulfillmentEnv
    semantic: SemanticMemory | None = None
    episodic: EpisodicMemory | None = None
    calls: list[dict] = field(default_factory=list)


def _cpt_status(ctx: ToolContext) -> Any:
    return ctx.env.cpt_status()


def _forecast(ctx: ToolContext, hours: int = 3) -> Any:
    hours = int(hours)
    if not 1 <= hours <= 6:
        raise ValueError("hours must be in [1, 6]")
    return ctx.env.forecast(hours)


def _rates(ctx: ToolContext) -> Any:
    return ctx.env.current_rates()


def _alerts(ctx: ToolContext) -> Any:
    return ctx.env.active_alerts() or ["no active alerts"]


def _simulate(ctx: ToolContext, allocation: dict | None = None) -> Any:
    alloc, ok, reason = validate_allocation(allocation, ctx.env.headcount, fallback=ctx.env.prev_alloc)
    if not ok:
        raise ValueError(f"invalid allocation: {reason}")
    return ctx.env.project_one_hour(alloc)


def _sop(ctx: ToolContext, query: str = "") -> Any:
    if ctx.semantic is None:
        raise ValueError("SOP library unavailable")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    return [h["text"] for h in ctx.semantic.search(query[:300], k=2)]


def _recall(ctx: ToolContext, query: str = "") -> Any:
    if ctx.episodic is None:
        raise ValueError("episodic memory unavailable")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    hits = ctx.episodic.search(query[:300], k=2)
    return [h["text"] for h in hits] or ["no relevant past episodes"]


TOOLS: dict[str, ToolSpec] = {t.name: t for t in [
    ToolSpec("get_cpt_status", "Outbound backlog by carrier pull time (CPT): units waiting at pick/pack/ship and hours left.",
             {}, _cpt_status),
    ToolSpec("get_forecast", "Expected inbound/outbound arrivals for the next `hours` hours.", {"hours": "int 1-6"},
             _forecast),
    ToolSpec("get_process_rates", "Current units per worker-hour for each process (reflects outages).", {}, _rates),
    ToolSpec("get_alerts", "Active operational alerts (carrier CPT changes, equipment outages).", {}, _alerts),
    ToolSpec("simulate_plan", "Expected one-hour outcome of a candidate allocation (what-if).",
             {"allocation": "object process->int"}, _simulate),
    ToolSpec("lookup_sop", "Retrieve relevant standard operating procedure (SOP) guidance.", {"query": "str"}, _sop,
             requires="semantic"),
    ToolSpec("recall_episodes", "Retrieve lessons from similar past shifts (episodic memory).", {"query": "str"},
             _recall, requires="episodic"),
]}


def available_tools(semantic: bool, episodic: bool, enabled: list[str] | None = None) -> list[ToolSpec]:
    out = []
    for spec in TOOLS.values():
        if enabled is not None and spec.name not in enabled:
            continue
        if spec.requires == "semantic" and not semantic:
            continue
        if spec.requires == "episodic" and not episodic:
            continue
        out.append(spec)
    return out


def describe_tools(specs: list[ToolSpec]) -> str:
    lines = []
    for s in specs:
        args = ", ".join(f"{k}: {v}" for k, v in s.args.items()) or "no args"
        lines.append(f"- {s.name}({args}): {s.description}")
    return "\n".join(lines)


def execute_tool(name: str, args: Any, ctx: ToolContext, allowed: set[str], max_chars: int = 1200
                 ) -> tuple[str, bool]:
    """Execute an allow-listed tool. Returns ``(serialised_result, ok)``; never raises."""
    if name not in allowed or name not in TOOLS:
        ctx.calls.append({"tool": name, "ok": False})
        return json.dumps({"error": f"unknown or disallowed tool '{name}'", "allowed": sorted(allowed)}), False
    if args is None:
        args = {}
    if not isinstance(args, dict):
        ctx.calls.append({"tool": name, "ok": False})
        return json.dumps({"error": "args must be a JSON object"}), False
    spec = TOOLS[name]
    extra = set(args) - set(spec.args)
    if extra:
        ctx.calls.append({"tool": name, "ok": False})
        return json.dumps({"error": f"unexpected args {sorted(extra)}"}), False
    try:
        result = spec.fn(ctx, **args)
        ok = True
        text = json.dumps(result, separators=(",", ":"))
    except Exception as exc:  # tool errors are surfaced to the agent, not raised
        ok = False
        text = json.dumps({"error": str(exc)[:200]})
    ctx.calls.append({"tool": name, "ok": ok})
    if len(text) > max_chars:
        text = text[: max_chars - 15] + '..."truncated"'
    return text, ok
