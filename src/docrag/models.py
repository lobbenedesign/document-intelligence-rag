"""Core domain types.

Kept dependency-free (stdlib dataclasses only) so ingestion and retrieval
logic can be unit tested without pulling in scikit-learn, FastAPI or an LLM
client — same design choice as models.py in transaction-intelligence-agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Document:
    """A source document before chunking. `source_type` is a free-form label
    (foglio_informativo, regolamento, informativa_privacy, ...) surfaced in
    citations so an answer can say *what kind* of document it drew from."""

    document_id: str
    title: str
    source_type: str
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """A contiguous slice of a Document's text, the unit that gets embedded
    and retrieved. `chunk_index` is the chunk's position within its document,
    used to order citations and to compute overlap during chunking."""

    chunk_id: str
    document_id: str
    document_title: str
    source_type: str
    chunk_index: int
    text: str


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Citation:
    document_title: str
    source_type: str
    chunk_id: str
    snippet: str


@dataclass(slots=True)
class RagAnswer:
    """The result of a single question. `grounded=False` means no retrieved
    chunk cleared the similarity threshold — the answer text is then a
    refusal, not a guess, and `citations` is empty by construction. See
    docs/adr/0002 for why refusing is the deliberate default, not a
    fallback path to minimize."""

    query: str
    answer_text: str
    grounded: bool
    citations: list[Citation] = field(default_factory=list)
    retrieval_results: list[RetrievalResult] = field(default_factory=list)
