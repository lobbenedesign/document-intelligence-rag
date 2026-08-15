from docrag.embeddings.tfidf import TfidfEmbedder
from docrag.ingestion.chunker import chunk_documents
from docrag.ingestion.corpus import CORPUS
from docrag.llm.fake import FakeAnswerSynthesizer
from docrag.rag_service import REFUSAL_TEXT, RagService
from docrag.retrieval.retriever import Retriever


def _service(**kwargs) -> RagService:
    retriever = Retriever(TfidfEmbedder())
    retriever.index(chunk_documents(CORPUS))
    return RagService(retriever, FakeAnswerSynthesizer(), **kwargs)


class TestRagServiceGrounding:
    def test_on_topic_query_is_grounded_with_citations(self):
        answer = _service().ask("Quanto costa il canone annuo del conto corrente base?")
        assert answer.grounded is True
        assert answer.citations
        assert answer.answer_text != REFUSAL_TEXT

    def test_off_topic_query_is_refused_with_no_citations(self):
        answer = _service().ask("Come si cucina la carbonara?")
        assert answer.grounded is False
        assert answer.citations == []
        assert answer.answer_text == REFUSAL_TEXT

    def test_refusal_still_carries_raw_retrieval_results_for_audit(self):
        # even a refused answer keeps what was retrieved (below threshold) —
        # useful for debugging why the threshold triggered, without ever
        # exposing it to the user as a citation. Uses a query with *some*
        # vocabulary overlap with the corpus (unlike "carbonara", which has
        # none at all and legitimately retrieves nothing to begin with).
        answer = _service().ask("Quanti pianeti ci sono nel sistema solare?")
        assert answer.grounded is False
        assert answer.retrieval_results  # something was retrieved, just not grounded enough

    def test_citation_snippet_is_never_longer_than_the_configured_max(self):
        answer = _service().ask("Quanto costa il canone annuo del conto corrente base?")
        for c in answer.citations:
            assert len(c.snippet) <= 165  # SNIPPET_MAX_CHARS + ellipsis slack

    def test_a_very_high_threshold_refuses_everything(self):
        answer = _service(min_similarity=0.99).ask("Quanto costa il canone annuo del conto corrente base?")
        assert answer.grounded is False

    def test_a_zero_threshold_grounds_even_weak_matches(self):
        answer = _service(min_similarity=0.0).ask("Quanti pianeti ci sono nel sistema solare?")
        # with threshold 0, whatever scored highest (even near-zero) is grounded
        assert answer.grounded is True

    def test_a_query_with_zero_vocabulary_overlap_retrieves_nothing_at_all(self):
        # "carbonara" shares no stem with anything in the corpus: the TF-IDF
        # query vector is all zeros, so there is nothing to rank — not even
        # a low-scoring result. Distinct from the threshold-filtering case
        # above, and worth telling apart when debugging a refusal.
        answer = _service(min_similarity=0.0).ask("Come si cucina la carbonara?")
        assert answer.grounded is False
        assert answer.retrieval_results == []

    def test_citations_are_ordered_the_same_as_retrieval_ranking(self):
        answer = _service().ask("Quanto costa il canone annuo del conto corrente base?")
        chunk_ids = [c.chunk_id for c in answer.citations]
        grounded_result_ids = [
            r.chunk.chunk_id for r in answer.retrieval_results if r.score >= 0.10
        ]
        assert chunk_ids == grounded_result_ids
