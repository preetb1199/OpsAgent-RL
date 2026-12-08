"""Agent memory: a small dense vector store plus semantic (SOP RAG) and episodic memory.

* ``SemanticMemory`` – retrieval-augmented grounding over SOP documents (data/sops/*.md),
  chunked by markdown section.
* ``EpisodicMemory`` – (situation, action, outcome / reflection) records written after
  each episode; read back via the ``recall_episodes`` tool or injected into the prompt
  (Reflexion-style verbal reinforcement learning).

The default embedder is a dependency-free hashed bag of word and character n-grams
(deterministic, no fitting). ``sentence-transformers`` can be used when installed.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Signed feature hashing of word unigrams/bigrams and char 3-grams, L2-normalised."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        toks = [f"w:{w}" for w in words]
        toks += [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
        joined = " ".join(words)
        toks += [f"c:{joined[i:i + 3]}" for i in range(max(0, len(joined) - 2))]
        return toks

    def _hash(self, tok: str) -> int:
        h = 2166136261
        for ch in tok.encode("utf-8"):
            h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
        return h

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in self._tokens(t):
                h = self._hash(tok)
                out[i, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


class SentenceTransformerEmbedder:  # pragma: no cover - optional dependency
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def make_embedder(name: str = "hashing") -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name.startswith("st:"):
        return SentenceTransformerEmbedder(name[3:])
    raise ValueError(f"unknown embedder {name!r}")


class VectorStore:
    """Exact cosine-similarity search over normalised embeddings (adequate at this scale)."""

    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder or HashingEmbedder()
        self.records: list[dict] = []
        self._mat: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.records)

    def add(self, texts: Iterable[str], metas: Iterable[dict] | None = None) -> None:
        texts = list(texts)
        if not texts:
            return
        metas = list(metas) if metas is not None else [{} for _ in texts]
        emb = self.embedder.encode(texts)
        for t, m in zip(texts, metas):
            self.records.append({"text": t, **m})
        self._mat = emb if self._mat is None else np.vstack([self._mat, emb])

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not self.records or self._mat is None:
            return []
        q = self.embedder.encode([query])[0]
        sims = self._mat @ q
        idx = np.argsort(-sims)[:k]
        return [{**self.records[i], "score": float(sims[i])} for i in idx]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for r in self.records:
                f.write(json.dumps(r) + "\n")

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder | None = None) -> VectorStore:
        vs = cls(embedder)
        recs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        vs.add([r.pop("text") for r in recs], recs)
        return vs


def chunk_markdown(text: str, source: str) -> list[tuple[str, dict]]:
    chunks: list[tuple[str, dict]] = []
    current: list[str] = []
    title = source
    for line in text.splitlines():
        if line.startswith("#"):
            if current and any(s.strip() for s in current):
                chunks.append((f"{title}: " + " ".join(s.strip() for s in current if s.strip()), {"source": source}))
            title = line.lstrip("#").strip()
            current = []
        else:
            current.append(line)
    if current and any(s.strip() for s in current):
        chunks.append((f"{title}: " + " ".join(s.strip() for s in current if s.strip()), {"source": source}))
    return chunks


class SemanticMemory(VectorStore):
    @classmethod
    def from_dir(cls, directory: str | Path, embedder: Embedder | None = None) -> SemanticMemory:
        mem = cls(embedder)
        for p in sorted(Path(directory).glob("*.md")):
            ch = chunk_markdown(p.read_text(), p.stem)
            mem.add([c[0] for c in ch], [c[1] for c in ch])
        return mem


class EpisodicMemory(VectorStore):
    """Stores per-episode lessons keyed by a situation description."""

    def add_episode(self, situation: str, lesson: str, outcome: dict) -> None:
        text = f"Situation: {situation} | Lesson: {lesson}"
        self.add([text], [{"outcome": outcome}])
