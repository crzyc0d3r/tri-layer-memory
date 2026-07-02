"""TriLayerMemory: writes one fact into all three stores in a single pass.

This mirrors an ECL-style (Extract -> Cognify -> Load) pipeline: every fact is
parsed for entities/relations, embedded, and recorded with provenance, so the
vector index and the entity graph are built together instead of glued on later.
"""

from __future__ import annotations

from dataclasses import dataclass

from stores import GraphStore, RelationalStore, VectorStore


@dataclass
class Relation:
    """A structured (subject, relation, object) edge extracted from a fact."""

    subject: str
    relation: str
    obj: str


class TriLayerMemory:
    def __init__(self, vocabulary: dict[str, str] | None = None) -> None:
        self.relational = RelationalStore()
        self.vector = VectorStore()
        self.graph = GraphStore()
        # Domain vocabulary maps surface forms to a single canonical entity,
        # so "final exams" and "finals" collapse into one graph node.
        self.vocabulary = vocabulary or {}
        self._counter = 0

    def canonical(self, entity: str) -> str:
        key = entity.strip().lower()
        return self.vocabulary.get(key, key)

    def remember(
        self,
        text: str,
        relations: list[Relation],
        source: str,
        access: str = "shared",
    ) -> str:
        """Extract -> Cognify -> Load: one fact into all three stores at once."""
        self._counter += 1
        fact_id = f"f{self._counter}"

        # Load: provenance
        self.relational.add(fact_id, text, source, access)
        # Load: retrieval
        self.vector.add(fact_id, text)
        # Load: reasoning graph (canonicalised entities)
        for rel in relations:
            self.graph.add_edge(
                self.canonical(rel.subject),
                rel.relation,
                self.canonical(rel.obj),
                fact_id,
            )
        return fact_id

    def recall_vector_only(self, query: str, k: int = 2) -> list[str]:
        """Baseline: pure similarity search. Misses bridge facts."""
        return [fid for fid, _score in self.vector.search(query, k=k)]

    def recall_tri_layer(self, query: str, entities: list[str], k: int = 2) -> list[str]:
        """Similarity seeds + graph expansion over `entities`, deduplicated."""
        seeds = [fid for fid, _score in self.vector.search(query, k=k)]
        canon = {self.canonical(e) for e in entities}
        graph_facts = self.graph.expand(canon, hops=2)
        # Preserve vector order first, then append graph-only bridge facts.
        ordered = list(dict.fromkeys(seeds))
        for fid in sorted(graph_facts):
            if fid not in ordered:
                ordered.append(fid)
        return ordered
