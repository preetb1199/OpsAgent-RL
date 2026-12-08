import numpy as np
from tests_paths import REPO

from opsagent.memory.store import EpisodicMemory, HashingEmbedder, SemanticMemory, VectorStore, chunk_markdown


def test_hashing_embedder_normalised_deterministic():
    e = HashingEmbedder(256)
    a, b = e.encode(["carrier pull time moved"]), e.encode(["carrier pull time moved"])
    assert np.allclose(a, b) and np.isclose(np.linalg.norm(a), 1.0)


def test_sop_retrieval_ranks_relevant_section():
    mem = SemanticMemory.from_dir(REPO / "data" / "sops")
    assert len(mem) >= 8
    top = mem.search("pack lines down equipment outage", k=1)[0]
    assert "outage" in top["text"].lower()
    top = mem.search("carrier pulled CPT earlier", k=1)[0]
    assert "cpt" in top["text"].lower()


def test_episodic_roundtrip(tmp_path):
    m = EpisodicMemory()
    m.add_episode("hour 3 pack backlog high alerts: pack lines down", "add pack workers early", {"missed": 10})
    m.add_episode("hour 1 inbound backlog high", "borrow stow workers later", {"missed": 0})
    assert "pack" in m.search("pack lines down", 1)[0]["text"]
    m.save(tmp_path / "m.jsonl")
    m2 = VectorStore.load(tmp_path / "m.jsonl")
    assert len(m2) == 2 and m2.records[0]["outcome"]["missed"] == 10


def test_chunk_markdown():
    ch = chunk_markdown("# A\nx\n\n# B\ny z", "src")
    assert [c[0] for c in ch] == ["A: x", "B: y z"]
    assert VectorStore().search("q") == []
