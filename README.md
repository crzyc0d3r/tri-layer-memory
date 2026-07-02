# tri-layer-memory

A tiny, dependency-light demonstration of why agent memory should be built from
**three complementary stores** instead of a single vector database, and how the
missing layers cause multi-hop questions to fail.

## The problem

Most agents store memories in a vector database and retrieve by similarity. That
works for "recognise something similar to the query," but it silently breaks on
questions that need **more than one hop** of reasoning. The reason is that the
fact bridging two ideas often shares no words with the query, so it lands far
away in embedding space and never makes it into the retrieved context. The agent
then answers with partial information or invents a plausible-sounding guess.

Making the context window bigger does not fix this. Relevant facts buried in the
middle of a long context get ignored (the "lost in the middle" effect), so a
bigger window just gives the model more room to miss things.

## The fix: three layers, each doing a distinct job

| Layer | Store | Question it answers |
|-------|-------|---------------------|
| Provenance | relational (SQLite) | Where did this fact come from, when, who can see it? |
| Retrieval | vector (cosine over hashed bag-of-words) | What does this fact mean / what is it similar to? |
| Reasoning | graph (entity edges) | How do facts connect across entities? |

A fact is written into all three stores in a **single pass** (an
Extract -> Cognify -> Load style pipeline), so the vector index and the entity
graph stay synchronised rather than being stitched together afterwards. A small
domain vocabulary collapses surface forms ("finals" -> "final exams") onto one
canonical graph node so duplicates do not fragment the reasoning layer.

Retrieval then combines a similarity search (to seed relevant entities) with a
2-hop graph walk (to pull in the bridge facts that similarity alone would miss).

## Worked example

```
F1  Mark is a student in Grade 10.
F2  Grade 10 has its final exams in March.          <- bridge fact
F3  The library closes two weeks before final exams.

Q   "Will the library be open next week?"
```

Vector-only retrieval returns F1 and F3 (they mention Mark / the library) but
drops F2, which mentions neither. The graph layer walks
`Mark -> Grade 10 -> final exams -> library` and recovers F2, so the agent can
actually reason about the answer.

## Code map

| File | Purpose |
|------|---------|
| `stores.py` | The three stores: `RelationalStore`, `VectorStore`, `GraphStore`, plus a deterministic hashed embedding (no model download). |
| `memory.py` | `TriLayerMemory` — writes one fact into all three stores at once; `recall_vector_only` vs `recall_tri_layer`. |
| `demo.py` | Reproduces the bridge-fact failure and the graph-layer fix end to end. |
| `test_memory.py` | Asserts vector-only misses the bridge fact and tri-layer recovers it. |
| `requirements.txt` | Just numpy. |

## How the pieces fit

```mermaid
flowchart TD
    F[New fact] --> E[Extract entities + relations]
    E --> R[Relational store: provenance]
    E --> V[Vector store: embedding]
    E --> G[Graph store: entity edges]
    Q[Query] --> S[Similarity search seeds]
    S --> V
    S --> W[2-hop graph walk]
    W --> G
    W --> A[Merged context: seeds + bridge facts]
```

## Run it

```bash
pip install -r requirements.txt
python demo.py          # see the failure and the fix
python test_memory.py   # or: pytest
```

## Related open-source work

The idea of unifying vector, graph, and relational memory behind one ingestion
pass is implemented at production scale by [Cognee](https://github.com/topoteretes/cognee)
(open source). This repo is a from-scratch teaching model of the same principle,
not a wrapper around it.
