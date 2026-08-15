"""Deterministic, offline answer synthesizer.

This is what `make demo`, the FastAPI service (by default) and the whole
test suite run against. It is extractive, not generative: it presents the
top-ranked retrieved chunk(s) verbatim with their citation, rather than
paraphrasing or reasoning over them. Honest trade-off, same family as
`FakeLLM` in transaction-intelligence-agent (docs/adr/0001 there) — it
cannot synthesize an answer that spans multiple chunks into one fluent
sentence, but it never invents a fact that is not literally present in the
retrieved text either, which for an offline default is the safer failure
mode. Swapping in `OpenAIAnswerSynthesizer` upgrades this to genuine
generative synthesis without changing `RagService` or the retriever.
"""

from __future__ import annotations

from docrag.models import RetrievalResult

MAX_CHUNKS_IN_ANSWER = 2


class FakeAnswerSynthesizer:
    def synthesize(self, query: str, results: list[RetrievalResult]) -> str:
        if not results:
            return "Nessun documento pertinente disponibile per rispondere."

        parts = []
        for result in results[:MAX_CHUNKS_IN_ANSWER]:
            chunk = result.chunk
            parts.append(f"[{chunk.document_title}] {chunk.text}")
        return "\n\n".join(parts)
