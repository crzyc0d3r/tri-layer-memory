"""Reproduce the multi-hop retrieval failure and show how a graph layer fixes it.

Scenario (the classic "bridge fact" problem):
    F1: Mark is in Grade 10.
    F2: Grade 10 has final exams in March.       <- the bridge fact
    F3: The library closes 2 weeks before final exams.

Question: "Will the library be open next week?"
A pure vector store retrieves facts that mention Mark or the library, but the
bridge fact (F2) mentions neither, so it is left out and the agent answers with
partial information. The graph layer walks Mark -> Grade 10 -> final exams ->
library and pulls every fact on that path.
"""

from memory import Relation, TriLayerMemory


def build_memory() -> TriLayerMemory:
    vocab = {
        "finals": "final exams",
        "the library": "library",
        "mark's grade": "grade 10",
    }
    mem = TriLayerMemory(vocabulary=vocab)

    mem.remember(
        "Mark is a student in Grade 10.",
        [Relation("Mark", "in_grade", "Grade 10")],
        source="enrollment_records",
    )
    mem.remember(
        "Grade 10 has its final exams in March.",
        [Relation("Grade 10", "has_event", "final exams")],
        source="academic_calendar",
    )
    mem.remember(
        "The library closes two weeks before final exams.",
        [Relation("library", "closes_before", "final exams")],
        source="facilities_notice",
    )
    return mem


def show(title: str, mem: TriLayerMemory, fact_ids: list[str]) -> None:
    print(f"\n{title}")
    for fid in fact_ids:
        prov = mem.relational.provenance(fid)
        print(f"  [{fid}] {prov['text']}  (source: {prov['source']})")


def main() -> None:
    mem = build_memory()
    query = "Will the library be open next week?"
    entities = ["Mark", "library"]

    print("=" * 68)
    print("Query:", query)
    print("=" * 68)

    vec = mem.recall_vector_only(query, k=2)
    show("Vector-only retrieval (similarity search):", mem, vec)

    tri = mem.recall_tri_layer(query, entities=entities, k=2)
    show("Tri-layer retrieval (similarity seeds + 2-hop graph):", mem, tri)

    bridge = [f for f in tri if f not in vec]
    print("\nBridge facts recovered only by the graph layer:", bridge or "none")
    print(
        "\nWithout the bridge fact, the agent cannot connect Mark's grade to the\n"
        "exam date, so it would guess whether the library is open. The graph layer\n"
        "supplies the missing hop and the answer becomes well grounded."
    )


if __name__ == "__main__":
    main()
