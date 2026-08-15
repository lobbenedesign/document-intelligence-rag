"""Answer-synthesis provider abstraction — the RAG-specific counterpart of
`llm.base.LLMClient` in transaction-intelligence-agent. Deliberately narrow:
a synthesizer only ever turns (query, already-retrieved chunks) into text.
It never decides *whether* to answer — that grounding decision is
`RagService`'s, made before the synthesizer is even called (docs/adr/0002)."""

from __future__ import annotations

from typing import Protocol

from docrag.models import RetrievalResult


class AnswerSynthesizer(Protocol):
    def synthesize(self, query: str, results: list[RetrievalResult]) -> str: ...
