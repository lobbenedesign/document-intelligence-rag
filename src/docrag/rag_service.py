"""RAG orchestration: retrieve, then decide whether there is enough grounding
to answer at all, only then synthesize.

See docs/adr/0002 for why the refusal path is the deliberate default, not an
edge case bolted on afterward: a system answering questions about fees,
penalties and contractual terms that confidently invents an answer when it
has no relevant document is a worse failure than one that says "I don't
know" — the same principle `ToolRegistry.dispatch` in
transaction-intelligence-agent applies to tool-call errors, applied here to
retrieval that comes back empty-handed.
"""

from __future__ import annotations

from docrag.llm.base import AnswerSynthesizer
from docrag.models import Citation, RagAnswer, RetrievalResult
from docrag.retrieval.retriever import Retriever

DEFAULT_TOP_K = 3
DEFAULT_MIN_SIMILARITY = 0.10
REFUSAL_TEXT = (
    "Non ho trovato, nei documenti disponibili, informazioni sufficientemente pertinenti "
    "per rispondere con sicurezza a questa domanda. Prova a riformularla o verifica con "
    "il servizio clienti."
)
SNIPPET_MAX_CHARS = 160


class RagService:
    def __init__(
        self,
        retriever: Retriever,
        synthesizer: AnswerSynthesizer,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ) -> None:
        self._retriever = retriever
        self._synthesizer = synthesizer
        self._top_k = top_k
        self._min_similarity = min_similarity

    def ask(self, query: str) -> RagAnswer:
        all_results = self._retriever.search(query, top_k=self._top_k)
        grounded_results = [r for r in all_results if r.score >= self._min_similarity]

        if not grounded_results:
            return RagAnswer(
                query=query,
                answer_text=REFUSAL_TEXT,
                grounded=False,
                citations=[],
                retrieval_results=all_results,
            )

        answer_text = self._synthesizer.synthesize(query, grounded_results)
        citations = [self._to_citation(r) for r in grounded_results]

        return RagAnswer(
            query=query,
            answer_text=answer_text,
            grounded=True,
            citations=citations,
            retrieval_results=all_results,
        )

    @staticmethod
    def _to_citation(result: RetrievalResult) -> Citation:
        chunk = result.chunk
        snippet = chunk.text[:SNIPPET_MAX_CHARS]
        if len(chunk.text) > SNIPPET_MAX_CHARS:
            snippet = snippet.rsplit(" ", 1)[0] + "…"
        return Citation(
            document_title=chunk.document_title,
            source_type=chunk.source_type,
            chunk_id=chunk.chunk_id,
            snippet=snippet,
        )
