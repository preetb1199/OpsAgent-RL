import json

from opsagent.memory.store import EpisodicMemory
from opsagent.policies.agent import AgentConfig, AgentPolicy
from opsagent.policies.llm_backends import MixtureBackend, ScriptedBackend
from opsagent.policies.multi_agent import MultiAgentPolicy, ReflexionPolicy
from opsagent.sim.scenarios import make_env

FINAL = json.dumps({"thought": "go", "allocation": {"receive": 5, "stow": 8, "pick": 9, "pack": 10, "ship": 4}})


def test_scripted_agent_valid_and_uses_tools():
    envs = [make_env("carrier_disruption", s, 6) for s in range(3)]
    agent = AgentPolicy(ScriptedBackend(seed=0), AgentConfig(tool_budget=3))
    while not envs[0].done:
        ds = agent.run_decisions(envs)
        for e, d in zip(envs, ds):
            assert d.valid and d.n_tool_calls <= 3
            assert d.messages[0]["role"] == "system" and d.messages[-1]["role"] == "assistant"
            e.step(d.allocation)
    assert any("get_cpt_status" in d.tools_used for d in ds)


def test_tool_then_final(env, fixed_backend):
    agent = AgentPolicy(fixed_backend(['{"thought":"c","tool":"get_cpt_status","args":{}}', FINAL]), AgentConfig())
    d = agent.run_decisions([env])[0]
    assert d.valid and d.n_tool_calls == 1 and d.allocation["pick"] == 9
    assert d.messages[3]["content"].startswith("TOOL_RESULT get_cpt_status")


def test_garbage_output_falls_back_and_counts(env, fixed_backend):
    agent = AgentPolicy(fixed_backend(["lol no json"]), AgentConfig(tool_budget=1))
    d = agent.run_decisions([env])[0]
    assert not d.valid and d.meta["format_errors"] >= 1
    assert sum(d.allocation.values()) <= env.headcount


def test_tool_budget_enforced(env, fixed_backend):
    loop = '{"thought":"again","tool":"get_alerts","args":{}}'
    agent = AgentPolicy(fixed_backend([loop]), AgentConfig(tool_budget=2))
    d = agent.run_decisions([env])[0]
    assert d.n_tool_calls == 2 and not d.valid and d.n_tool_errors >= 1


def test_invalid_allocation_flagged(env, fixed_backend):
    agent = AgentPolicy(fixed_backend(['{"allocation": {"pick": 999}}']), AgentConfig())
    d = agent.run_decisions([env])[0]
    assert not d.valid and "exceeds" in d.meta["invalid_reason"]


def test_no_tools_mode_includes_cpt_status(env, fixed_backend):
    agent = AgentPolicy(fixed_backend([FINAL]), AgentConfig(tools_enabled=False))
    msgs = agent.build_messages(env)
    assert "CPT status" in msgs[1]["content"] and agent.allowed == set()


def test_multi_agent_within_headcount():
    envs = [make_env("pack_outage", s, 5) for s in range(2)]
    pol = MultiAgentPolicy(ScriptedBackend(seed=1))
    for d, e in zip(pol.act_batch(envs), envs):
        assert d.valid and sum(d.allocation.values()) <= e.headcount


def test_reflexion_stores_and_injects_lessons():
    agent = AgentPolicy(ScriptedBackend(seed=0), AgentConfig(), episodic=EpisodicMemory())
    pol = ReflexionPolicy(agent)
    envs = [make_env("carrier_disruption", 0, 4)]
    while not envs[0].done:
        envs[0].step(pol.act_batch(envs)[0].allocation)
    pol.on_episode_end(envs)
    assert len(agent.episodic) == 1 and pol.lessons
    msgs = agent.build_messages(make_env("carrier_disruption", 1, 4))
    assert "Lessons from previous shifts" in msgs[1]["content"]


def test_mixture_backend_routes(env, fixed_backend):
    mix = MixtureBackend(fixed_backend(["garbage"]), ScriptedBackend(seed=0), mix=1.0)
    agent = AgentPolicy(mix, AgentConfig())
    assert agent.run_decisions([env])[0].valid
