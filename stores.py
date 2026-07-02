"""Three complementary memory stores: relational, vector, and graph.

Each store answers a question the others cannot:
- RelationalStore: where did a fact come from, and when? (provenance)
- VectorStore:     what does a fact mean / what is it similar to? (retrieval)
- GraphStore:      how do facts connect across entities? (reasoning)
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import defaultdict

import numpy as np

DIM = 1024  # hashed bag-of-words embedding dimension


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def embed(text: str) -> np.ndarray:
    """Deterministic hashed bag-of-words embedding (no model download needed)."""
    vec = np.zeros(DIM, dtype=np.float64)
    for tok in tokenize(text):
        idx = hash(("bucket", tok)) % DIM
        sign = 1.0 if hash(("sign", tok)) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class RelationalStore:
    """Provenance layer: source, timestamp, and access scope for every fact."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE TABLE facts ("
            " id TEXT PRIMARY KEY, text TEXT, source TEXT,"
            " access TEXT, created_at REAL)"
        )

    def add(self, fact_id: str, text: str, source: str, access: str = "shared") -> None:
        self.conn.execute(
            "INSERT INTO facts VALUES (?, ?, ?, ?, ?)",
            (fact_id, text, source, access, time.time()),
        )

    def provenance(self, fact_id: str) -> dict:
        row = self.conn.execute(
            "SELECT text, source, access, created_at FROM facts WHERE id = ?",
            (fact_id,),
        ).fetchone()
        return {
            "text": row[0],
            "source": row[1],
            "access": row[2],
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(row[3])),
        }


class VectorStore:
    """Retrieval layer: cosine similarity over hashed bag-of-words embeddings."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.texts: dict[str, str] = {}
        self.matrix: np.ndarray | None = None

    def add(self, fact_id: str, text: str) -> None:
        vec = embed(text).reshape(1, -1)
        self.matrix = vec if self.matrix is None else np.vstack([self.matrix, vec])
        self.ids.append(fact_id)
        self.texts[fact_id] = text

    def search(self, query: str, k: int = 2) -> list[tuple[str, float]]:
        q = embed(query)
        sims = self.matrix @ q
        order = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in order]


class GraphStore:
    """Reasoning layer: entity graph with edges labelled by the fact they came from."""

    def __init__(self) -> None:
        self.adj: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    def add_edge(self, src: str, rel: str, dst: str, fact_id: str) -> None:
        self.adj[src].append((rel, dst, fact_id))
        self.adj[dst].append((f"inv:{rel}", src, fact_id))

    def expand(self, seeds: set[str], hops: int = 2) -> set[str]:
        """Return every fact id reachable within `hops` hops of the seed entities."""
        frontier, seen, facts = set(seeds), set(seeds), set()
        for _ in range(hops):
            nxt = set()
            for entity in frontier:
                for _rel, dst, fact_id in self.adj.get(entity, []):
                    facts.add(fact_id)
                    if dst not in seen:
                        seen.add(dst)
                        nxt.add(dst)
            frontier = nxt
        return facts
