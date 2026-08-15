#!/usr/bin/env python3
"""End-to-end CLI demo — no server, no API key needed.

Indexes the synthetic banking corpus, runs the labeled evaluation set
(docs/adr/0003), then fires representative on-topic and off-topic questions
at the RAG pipeline (using TfidfEmbedder + FakeAnswerSynthesizer) and prints
the answers with their citations, or the refusal when nothing is
sufficiently pertinent.

Run with: `python scripts/demo.py` or `make demo`.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from docrag.embeddings.tfidf import TfidfEmbedder
from docrag.eval.harness import evaluate
from docrag.ingestion.chunker import chunk_documents
from docrag.ingestion.corpus import CORPUS
from docrag.llm.fake import FakeAnswerSynthesizer
from docrag.rag_service import RagService
from docrag.retrieval.retriever import Retriever

DEMO_QUERIES = [
    "Quanto costa il canone annuo del conto corrente base?",
    "Cosa succede se non pago le rate del mutuo?",
    "Come faccio a presentare un reclamo?",
    "Posso disdire un abbonamento Netflix?",  # off-topic: must be refused
]


def main() -> None:
    print("=" * 72)
    print("Document Intelligence RAG — demo end-to-end")
    print("=" * 72)

    t0 = time.perf_counter()
    chunks = chunk_documents(CORPUS)
    retriever = Retriever(TfidfEmbedder())
    retriever.index(chunks)
    index_ms = (time.perf_counter() - t0) * 1000

    print(f"\nIndicizzati {len(CORPUS)} documenti in {len(chunks)} chunk ({index_ms:.1f} ms).")

    service = RagService(retriever, FakeAnswerSynthesizer())

    print("\n" + "-" * 72)
    print("Valutazione su set etichettato (docs/eval/labeled_queries.py)")
    print("-" * 72)
    t0 = time.perf_counter()
    report = evaluate(service)
    eval_ms = (time.perf_counter() - t0) * 1000
    print(f"  {len(report.outcomes)} query valutate in {eval_ms:.1f} ms")
    print(f"  top-1 accuracy sulle query pertinenti: {report.on_topic_top1_accuracy:.1%}")
    print(f"  tasso di risposta sulle query pertinenti: {report.on_topic_answered_rate:.1%}")
    print(f"  tasso di rifiuto sulle query fuori tema: {report.off_topic_refusal_rate:.1%}")
    failures = report.failures()
    if failures:
        print(f"  {len(failures)} caso/i borderline (vedi README §Numeri misurati):")
        for f in failures:
            print(f"    - {f.query.query!r} (grounded={f.grounded}, top1={f.top1_document_id})")

    print("\n" + "-" * 72)
    print("Query di esempio")
    print("-" * 72)
    for query in DEMO_QUERIES:
        answer = service.ask(query)
        print(f"\n> {query}")
        if answer.grounded:
            print(answer.answer_text)
            for c in answer.citations:
                print(f"  [fonte: {c.document_title} · {c.chunk_id}]")
        else:
            print(f"(rifiutata) {answer.answer_text}")

    print("\n" + "=" * 72)
    print("Demo completata. Avvia il servizio con: uvicorn docrag.api.main:app --reload")
    print("=" * 72)


if __name__ == "__main__":
    main()
