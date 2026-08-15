"""Sentence-aware chunking.

Splitting on a fixed character count mid-sentence is the single most common
quality bug in hand-rolled RAG pipelines: it silently produces chunks that
end or start on a sentence fragment, degrading both what the embedder can
represent and what a citation reads like to a user. This chunker splits on
sentence boundaries first, then packs sentences into chunks up to
`max_chars`, repeating `overlap_sentences` sentences at the start of each
chunk after the first so a fact stated near a chunk boundary is not visible
to only one chunk's embedding.
"""

from __future__ import annotations

import re

from docrag.models import Chunk, Document

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

DEFAULT_MAX_CHARS = 500
DEFAULT_OVERLAP_SENTENCES = 1


def split_sentences(text: str) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_BOUNDARY.split(text.strip())]
    return [s for s in sentences if s]


def chunk_document(
    document: Document,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
) -> list[Chunk]:
    """Never mid-sentence, never empty: a single sentence longer than
    `max_chars` still becomes its own chunk rather than being cut, since a
    truncated sentence is worse than an over-length chunk for both retrieval
    and readability of the citation snippet."""
    sentences = split_sentences(document.text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0
    chunk_index = 0

    def flush() -> None:
        nonlocal current, current_len, chunk_index
        if not current:
            return
        text = " ".join(current)
        chunks.append(
            Chunk(
                chunk_id=f"{document.document_id}-chunk-{chunk_index:02d}",
                document_id=document.document_id,
                document_title=document.title,
                source_type=document.source_type,
                chunk_index=chunk_index,
                text=text,
            )
        )
        chunk_index += 1

    for sentence in sentences:
        candidate_len = current_len + len(sentence) + (1 if current else 0)
        if current and candidate_len > max_chars:
            flush()
            current = current[-overlap_sentences:] if overlap_sentences > 0 else []
            current_len = sum(len(s) for s in current) + max(0, len(current) - 1)
        current.append(sentence)
        current_len += len(sentence) + (1 if len(current) > 1 else 0)

    flush()
    return chunks


def chunk_documents(
    documents: list[Document],
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
) -> list[Chunk]:
    result: list[Chunk] = []
    for doc in documents:
        result.extend(chunk_document(doc, max_chars=max_chars, overlap_sentences=overlap_sentences))
    return result
