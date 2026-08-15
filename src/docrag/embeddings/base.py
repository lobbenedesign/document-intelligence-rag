"""Embedding provider abstraction.

Same shape as `llm.base.LLMClient` in transaction-intelligence-agent, and for
the same reason (see that project's docs/adr/0001): which embedding model a
bank runs — a local/on-prem model for data residency, or a hosted API — is
an infrastructure decision that gets revisited, not a design-time choice
`RagService` or the retriever should need to know about.
"""

from __future__ import annotations

from typing import Protocol


class EmbeddingClient(Protocol):
    """`fit` is a no-op for API-backed embedders (nothing to fit locally);
    for `TfidfEmbedder` it is where the vocabulary is learned from the
    corpus. Both must be called once, in that order, before `embed`."""

    def fit(self, corpus: list[str]) -> None: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...
