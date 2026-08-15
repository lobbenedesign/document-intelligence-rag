import pytest

from docrag.models import Chunk
from docrag.retrieval.vector_store import InMemoryVectorStore


def _chunk(chunk_id: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, document_id="d1", document_title="T", source_type="test",
        chunk_index=0, text="testo",
    )


class TestInMemoryVectorStore:
    def test_search_on_empty_store_returns_no_results(self):
        store = InMemoryVectorStore()
        assert store.search([1.0, 0.0], top_k=5) == []

    def test_identical_vector_scores_close_to_one(self):
        store = InMemoryVectorStore()
        store.add([_chunk("a")], [[1.0, 0.0, 0.0]])
        [result] = store.search([1.0, 0.0, 0.0], top_k=5)
        assert result.score == pytest.approx(1.0)

    def test_orthogonal_vectors_score_zero(self):
        store = InMemoryVectorStore()
        store.add([_chunk("a")], [[1.0, 0.0]])
        [result] = store.search([0.0, 1.0], top_k=5)
        assert result.score == pytest.approx(0.0)

    def test_results_ranked_by_score_descending(self):
        # cosine similarity is magnitude-invariant: what matters is each
        # vector's *direction* relative to the query [1, 0], not its length
        store = InMemoryVectorStore()
        store.add(
            [_chunk("low"), _chunk("high"), _chunk("mid")],
            [[0.1, 0.9], [0.9, 0.1], [0.5, 0.5]],  # low/high/mid alignment with [1, 0]
        )
        results = store.search([1.0, 0.0], top_k=3)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)
        assert results[0].chunk.chunk_id == "high"

    def test_top_k_limits_results(self):
        store = InMemoryVectorStore()
        store.add([_chunk(f"c{i}") for i in range(5)], [[float(i), 1.0] for i in range(5)])
        assert len(store.search([1.0, 1.0], top_k=2)) == 2

    def test_zero_vector_chunk_never_divides_by_zero(self):
        store = InMemoryVectorStore()
        store.add([_chunk("zero")], [[0.0, 0.0]])
        results = store.search([1.0, 0.0], top_k=5)
        assert results[0].score == pytest.approx(0.0)

    def test_zero_query_vector_returns_no_results(self):
        store = InMemoryVectorStore()
        store.add([_chunk("a")], [[1.0, 0.0]])
        assert store.search([0.0, 0.0], top_k=5) == []

    def test_mismatched_chunks_and_vectors_length_raises(self):
        store = InMemoryVectorStore()
        with pytest.raises(ValueError):
            store.add([_chunk("a"), _chunk("b")], [[1.0, 0.0]])

    def test_len_reports_indexed_chunk_count(self):
        store = InMemoryVectorStore()
        store.add([_chunk("a"), _chunk("b")], [[1.0, 0.0], [0.0, 1.0]])
        assert len(store) == 2
