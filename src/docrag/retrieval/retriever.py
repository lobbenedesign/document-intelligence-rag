"""Retriever: wires an EmbeddingClient to a vector store, index-time and
query-time, behind a single `search` call."""

from __future__ import annotations

from docrag.embeddings.base import EmbeddingClient
from docrag.models import Chunk, RetrievalResult
from docrag.retrieval.vector_store import InMemoryVectorStore


class Retriever:
    def __init__(self, embedder: EmbeddingClient) -> None:
        self._embedder = embedder
        self._store = InMemoryVectorStore()

    def index(self, chunks: list[Chunk]) -> None:
        self._embedder.fit([c.text for c in chunks])
        vectors = self._embedder.embed([c.text for c in chunks])
        self._store.add(chunks, vectors)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        [query_vector] = self._embedder.embed([query])
        return self._store.search(query_vector, top_k=top_k)

    def __len__(self) -> int:
        return len(self._store)
