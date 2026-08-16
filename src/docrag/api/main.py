"""FastAPI service exposing the RAG pipeline over HTTP.

`GET /` — chat console (static HTML/JS, no build step).
`GET /healthz` — liveness, plus how many documents/chunks are indexed.
`POST /ask` — natural-language question, returns the answer, whether it was
  grounded, and the citations backing it (empty when refused).
`GET /documents` — the indexed document list, for a UI or for debugging
  without going through retrieval at all.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from docrag.embeddings.base import EmbeddingClient
from docrag.ingestion.chunker import chunk_documents
from docrag.ingestion.corpus import CORPUS
from docrag.llm.base import AnswerSynthesizer
from docrag.llm.fake import FakeAnswerSynthesizer
from docrag.rag_service import RagService
from docrag.retrieval.retriever import Retriever

logger = logging.getLogger("docrag")

app = FastAPI(title="Document Intelligence RAG", version="0.1.0")

_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def console() -> FileResponse:
    return FileResponse(_STATIC_DIR / "index.html")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"error": "internal_error"})


def _build_embedder() -> EmbeddingClient:
    if os.environ.get("OPENAI_API_KEY"):
        from docrag.embeddings.openai_embedder import OpenAIEmbedder

        return OpenAIEmbedder()
    from docrag.embeddings.tfidf import TfidfEmbedder

    return TfidfEmbedder()


def _build_synthesizer() -> AnswerSynthesizer:
    if os.environ.get("OPENAI_API_KEY"):
        from docrag.llm.openai_client import OpenAIAnswerSynthesizer

        return OpenAIAnswerSynthesizer()
    return FakeAnswerSynthesizer()


_chunks = chunk_documents(CORPUS)
_retriever = Retriever(_build_embedder())
_retriever.index(_chunks)
_service = RagService(_retriever, _build_synthesizer())


class AskRequest(BaseModel):
    query: str


class CitationView(BaseModel):
    document_title: str
    source_type: str
    chunk_id: str
    snippet: str


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    citations: list[CitationView]


@app.get("/healthz")
def healthz() -> dict:
    return {
        "status": "ok",
        "documents_indexed": len(CORPUS),
        "chunks_indexed": len(_chunks),
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    result = _service.ask(request.query)
    return AskResponse(
        answer=result.answer_text,
        grounded=result.grounded,
        citations=[
            CitationView(
                document_title=c.document_title,
                source_type=c.source_type,
                chunk_id=c.chunk_id,
                snippet=c.snippet,
            )
            for c in result.citations
        ],
    )


@app.get("/documents")
def documents() -> dict:
    return {
        "count": len(CORPUS),
        "documents": [
            {"document_id": d.document_id, "title": d.title, "source_type": d.source_type}
            for d in CORPUS
        ],
    }
