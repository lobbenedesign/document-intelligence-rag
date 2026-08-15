from docrag.embeddings.tfidf import TfidfEmbedder
from docrag.ingestion.chunker import chunk_documents
from docrag.ingestion.corpus import CORPUS
from docrag.retrieval.retriever import Retriever


def _indexed_retriever() -> Retriever:
    retriever = Retriever(TfidfEmbedder())
    retriever.index(chunk_documents(CORPUS))
    return retriever


class TestRetriever:
    def test_indexes_all_chunks(self):
        retriever = _indexed_retriever()
        assert len(retriever) == len(chunk_documents(CORPUS))

    def test_relevant_query_ranks_the_correct_document_first(self):
        retriever = _indexed_retriever()
        [top, *_] = retriever.search("Quanto costa il canone annuo del conto corrente base?", top_k=3)
        assert top.chunk.document_id == "doc-conto-base"

    def test_stemming_makes_a_verb_form_query_match_a_noun_form_chunk(self):
        # the concrete fix documented in docs/adr/0003: without stemming this
        # query's top result was from an unrelated document
        retriever = _indexed_retriever()
        [top, *_] = retriever.search("Cosa succede se non pago le rate del mutuo?", top_k=3)
        assert top.chunk.document_id == "doc-mutuo-fisso"

    def test_off_topic_query_scores_low_across_the_board(self):
        retriever = _indexed_retriever()
        results = retriever.search("Come si cucina la carbonara?", top_k=3)
        assert all(r.score < 0.10 for r in results)
