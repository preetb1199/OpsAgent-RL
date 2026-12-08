import json

from opsagent.memory.store import SemanticMemory
from opsagent.tools.parsing import extract_first_json_object, parse_turn
from opsagent.tools.registry import TOOLS, ToolContext, available_tools, execute_tool


def test_parse_tool_and_final_and_noise():
    t = parse_turn('Sure! ```json\n{"thought": "x {not json}", "tool": "get_alerts", "args": {}}\n```')
    assert t.kind == "tool" and t.tool == "get_alerts" and "{not json}" in t.thought
    f = parse_turn('{"thought": "go", "allocation": {"pick": 3}}')
    assert f.kind == "final" and f.allocation == {"pick": 3}
    g = parse_turn('{"final": {"allocation": {"ship": 1}}}')
    assert g.kind == "final"
    assert parse_turn("no json here").kind == "invalid"
    assert parse_turn('{"thought": "hm"}').kind == "invalid"
    assert parse_turn('{"tool": 5}').kind == "invalid"
    assert parse_turn('{"tool": "x", "args": [1]}').kind == "invalid"


def test_extract_skips_broken_objects():
    assert json.loads(extract_first_json_object('{bad} then {"a": "}"}'))["a"] == "}"


def test_execute_tool_allowlist_and_args(env):
    ctx = ToolContext(env=env)
    allowed = {"get_cpt_status", "get_forecast", "simulate_plan"}
    out, ok = execute_tool("get_cpt_status", {}, ctx, allowed)
    assert ok and isinstance(json.loads(out), list)
    out, ok = execute_tool("lookup_sop", {"query": "x"}, ctx, allowed)
    assert not ok and "disallowed" in out
    out, ok = execute_tool("get_forecast", {"hours": 99}, ctx, allowed)
    assert not ok and "error" in out
    out, ok = execute_tool("get_forecast", {"bogus": 1}, ctx, allowed)
    assert not ok
    out, ok = execute_tool("simulate_plan", {"allocation": {"pick": -2}}, ctx, allowed)
    assert not ok
    out, ok = execute_tool("simulate_plan", {"allocation": {"pick": 10, "pack": 10}}, ctx, allowed)
    assert ok and "expected_shipped" in json.loads(out)
    assert len(ctx.calls) == 6


def test_truncation(env):
    out, ok = execute_tool("get_cpt_status", {}, ToolContext(env=env), {"get_cpt_status"}, max_chars=30)
    assert ok and len(out) <= 30


def test_memory_gated_tools():
    names = {t.name for t in available_tools(semantic=False, episodic=False)}
    assert "lookup_sop" not in names and "recall_episodes" not in names
    assert {t.name for t in available_tools(True, True)} == set(TOOLS)


def test_sop_tool(env, tmp_path):
    (tmp_path / "a.md").write_text("# Pack outage\nAdd pack workers when lines are down.\n# Other\nUnrelated text.")
    ctx = ToolContext(env=env, semantic=SemanticMemory.from_dir(tmp_path))
    out, ok = execute_tool("lookup_sop", {"query": "pack lines down"}, ctx, {"lookup_sop"})
    assert ok and "Pack outage" in json.loads(out)[0]
