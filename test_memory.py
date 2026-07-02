"""Sanity checks: vector-only misses the bridge fact, tri-layer recovers it."""

from demo import build_memory


def test_vector_only_misses_bridge_fact():
    mem = build_memory()
    vec = mem.recall_vector_only("Will the library be open next week?", k=2)
    # The bridge fact f2 (Grade 10 -> final exams) mentions neither Mark nor
    # the library, so similarity search should not surface it.
    assert "f2" not in vec


def test_tri_layer_recovers_bridge_fact():
    mem = build_memory()
    tri = mem.recall_tri_layer(
        "Will the library be open next week?", entities=["Mark", "library"], k=2
    )
    assert "f2" in tri  # graph walk pulls the bridge fact in
    assert {"f1", "f2", "f3"}.issubset(set(tri))


def test_canonicalisation_merges_surface_forms():
    mem = build_memory()
    assert mem.canonical("finals") == "final exams"
    assert mem.canonical("The Library") == "library"


if __name__ == "__main__":
    test_vector_only_misses_bridge_fact()
    test_tri_layer_recovers_bridge_fact()
    test_canonicalisation_merges_surface_forms()
    print("all tests passed")
