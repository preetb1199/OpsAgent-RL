import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def env():
    from opsagent.sim.scenarios import make_env

    return make_env("normal", seed=3, horizon=6)


class FixedBackend:
    """Returns a fixed sequence of turns per conversation (for agent-protocol tests)."""

    name = "fixed"

    def __init__(self, turns):
        self.turns = list(turns)

    def generate_batch(self, convs, *, temperature=0.0, max_new_tokens=64, contexts=None):
        out = []
        for c in convs:
            n = sum(1 for m in c if m["role"] == "assistant")
            out.append(self.turns[min(n, len(self.turns) - 1)])
        return out


@pytest.fixture
def fixed_backend():
    return FixedBackend


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from opsagent.policies.llm_backends import build_tiny_model

    return build_tiny_model(tmp_path_factory.mktemp("tiny") / "base", seed=0)
