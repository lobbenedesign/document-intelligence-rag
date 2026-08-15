"""Retrieval + grounding evaluation against docrag.eval.labeled_queries.

Two separate things are measured, deliberately not collapsed into one
"accuracy" number:
  - retrieval quality: for on-topic queries, did the top-ranked chunk come
    from the expected document?
  - grounding correctness: did RagService's threshold decide to answer
    on-topic queries and refuse off-topic ones — the behavior that actually
    reaches the user.
A retriever can have perfect top-1 accuracy on the queries it does answer
and still be a bad system if it also answers questions it has no business
answering; the two numbers together are what tells that story, one number
would hide it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from docrag.eval.labeled_queries import ALL_QUERIES, OFF_TOPIC_QUERIES, ON_TOPIC_QUERIES, LabeledQuery
from docrag.rag_service import RagService


@dataclass(slots=True)
class QueryOutcome:
    query: LabeledQuery
    grounded: bool
    top1_document_id: str | None


@dataclass(slots=True)
class EvalReport:
    outcomes: list[QueryOutcome] = field(default_factory=list)

    @property
    def on_topic_top1_accuracy(self) -> float:
        """Of the on-topic queries, fraction whose top-ranked retrieved
        chunk came from the expected document — measured regardless of
        whether the similarity threshold happened to ground the answer,
        so a retrieval regression shows up here even if it is not (yet)
        low enough to also flip the grounding decision."""
        on_topic = [o for o in self.outcomes if o.query.expected_document_id is not None]
        if not on_topic:
            return 0.0
        correct = sum(1 for o in on_topic if o.top1_document_id == o.query.expected_document_id)
        return correct / len(on_topic)

    @property
    def on_topic_answered_rate(self) -> float:
        on_topic = [o for o in self.outcomes if o.query.expected_document_id is not None]
        if not on_topic:
            return 0.0
        return sum(1 for o in on_topic if o.grounded) / len(on_topic)

    @property
    def off_topic_refusal_rate(self) -> float:
        off_topic = [o for o in self.outcomes if o.query.expected_document_id is None]
        if not off_topic:
            return 0.0
        return sum(1 for o in off_topic if not o.grounded) / len(off_topic)

    def failures(self) -> list[QueryOutcome]:
        """Queries where the system's observable behavior (grounded or not)
        was wrong — the punch list a reviewer actually wants, not just a
        percentage."""
        result = []
        for o in self.outcomes:
            expects_answer = o.query.expected_document_id is not None
            if expects_answer != o.grounded:
                result.append(o)
            elif expects_answer and o.top1_document_id != o.query.expected_document_id:
                result.append(o)
        return result


def evaluate(service: RagService, queries: list[LabeledQuery] | None = None) -> EvalReport:
    queries = queries if queries is not None else ALL_QUERIES
    outcomes = []
    for labeled in queries:
        answer = service.ask(labeled.query)
        top1 = answer.retrieval_results[0].chunk.document_id if answer.retrieval_results else None
        outcomes.append(QueryOutcome(query=labeled, grounded=answer.grounded, top1_document_id=top1))
    return EvalReport(outcomes=outcomes)


__all__ = ["EvalReport", "QueryOutcome", "evaluate", "ON_TOPIC_QUERIES", "OFF_TOPIC_QUERIES"]
