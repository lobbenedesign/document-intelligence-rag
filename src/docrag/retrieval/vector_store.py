"""In-memory vector store.

Deliberately not a real vector database (FAISS, pgvector, Pinecone): this
project's point is the chunking/retrieval/grounding logic, not vector-index
infrastructure at scale. A corpus of a few thousand chunks — the realistic
size for one bank's product documentation, not its entire archive — is
comfortably within brute-force cosine similarity's reach. Swapping this for
a real index behind the same two methods (`add`, `search`) is a single-file
change, same trade-off already made for TransactionStore in
transaction-intelligence-agent.
"""

from __future__ import annotations

import numpy as np

from docrag.models import Chunk, RetrievalResult


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self._chunks = list(chunks)
        matrix = np.asarray(vectors, dtype=np.float64)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # a zero vector (empty chunk) stays zero, never divides by zero
        self._vectors = matrix / norms

    def search(self, query_vector: list[float], top_k: int = 5) -> list[RetrievalResult]:
        if self._vectors is None or len(self._chunks) == 0:
            return []

        query = np.asarray(query_vector, dtype=np.float64)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return []
        query = query / query_norm

        scores = self._vectors @ query
        top_indices = np.argsort(-scores)[:top_k]
        return [RetrievalResult(chunk=self._chunks[i], score=float(scores[i])) for i in top_indices]

    def __len__(self) -> int:
        return len(self._chunks)
