from docrag.embeddings.tfidf import TfidfEmbedder
from docrag.eval.harness import evaluate
from docrag.eval.labeled_queries import ALL_QUERIES, LabeledQuery
from docrag.ingestion.chunker import chunk_documents
from docrag.ingestion.corpus import CORPUS
from docrag.llm.fake import FakeAnswerSynthesizer
from docrag.rag_service import RagService
from docrag.retrieval.retriever import Retriever


def _service() -> RagService:
    retriever = Retriever(TfidfEmbedder())
    retriever.index(chunk_documents(CORPUS))
    return RagService(retriever, FakeAnswerSynthesizer())


class TestEvaluate:
    def test_runs_the_full_labeled_set_by_default(self):
        report = evaluate(_service())
        assert len(report.outcomes) == len(ALL_QUERIES)

    def test_on_topic_top1_accuracy_is_high_on_the_real_corpus(self):
        # regression guard, documented and explained in README §Numeri misurati
        report = evaluate(_service())
        assert report.on_topic_top1_accuracy >= 0.9

    def test_off_topic_refusal_rate_is_perfect_on_the_real_corpus(self):
        report = evaluate(_service())
        assert report.off_topic_refusal_rate == 1.0

    def test_failures_lists_only_genuinely_wrong_outcomes(self):
        report = evaluate(_service())
        for outcome in report.failures():
            expects_answer = outcome.query.expected_document_id is not None
            wrong_grounding = expects_answer != outcome.grounded
            wrong_top1 = expects_answer and outcome.top1_document_id != outcome.query.expected_document_id
            assert wrong_grounding or wrong_top1

    def test_empty_query_list_yields_zeroed_metrics_not_a_crash(self):
        report = evaluate(_service(), queries=[])
        assert report.on_topic_top1_accuracy == 0.0
        assert report.on_topic_answered_rate == 0.0
        assert report.off_topic_refusal_rate == 0.0
        assert report.failures() == []

    def test_a_query_with_no_expectation_set_either_way_only_needs_refusal_or_answer(self):
        service = _service()
        custom = [LabeledQuery("Quanto costa il canone annuo del conto corrente base?", "doc-conto-base")]
        report = evaluate(service, queries=custom)
        assert report.on_topic_top1_accuracy == 1.0
