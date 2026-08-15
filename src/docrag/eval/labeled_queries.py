"""Hand-labeled evaluation set: on-topic queries paired with the document
they must retrieve, and off-topic queries that must be refused. Calibrated
empirically against the actual corpus and embedder — not written first and
hoped to pass, but derived by running real queries against the real index,
finding two false positives (see docs/adr/0003), fixing the stopword list,
and re-verifying every case here still holds after the fix.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LabeledQuery:
    query: str
    expected_document_id: str | None  # None means: must be refused, not answered


ON_TOPIC_QUERIES: list[LabeledQuery] = [
    LabeledQuery("Quanto costa il canone annuo del conto corrente base?", "doc-conto-base"),
    LabeledQuery("Quanto costa un prelievo ATM all'estero?", "doc-conto-base"),
    LabeledQuery("Qual è il limite massimo per un bonifico SEPA instant?", "doc-sepa-instant"),
    LabeledQuery("Cosa succede se il bonifico istantaneo non va a buon fine?", "doc-sepa-instant"),
    LabeledQuery("Come funziona il rimborso rateale della carta di credito?", "doc-carta-gold"),
    LabeledQuery("Cosa devo fare se mi rubano la carta di credito?", "doc-carta-gold"),
    LabeledQuery("Per quanto tempo vengono conservati i miei dati personali?", "doc-privacy"),
    LabeledQuery("Posso oppormi al trattamento dei miei dati per marketing?", "doc-privacy"),
    LabeledQuery("Come faccio a presentare un reclamo?", "doc-reclami"),
    LabeledQuery("Cosa è l'Arbitro Bancario Finanziario?", "doc-reclami"),
    LabeledQuery("Cosa succede se non pago le rate del mutuo?", "doc-mutuo-fisso"),
    LabeledQuery("Devo pagare una penale se estinguo il mutuo in anticipo?", "doc-mutuo-fisso"),
]

OFF_TOPIC_QUERIES: list[LabeledQuery] = [
    LabeledQuery("Che tempo fa domani a Milano?", None),
    LabeledQuery("Come si cucina la carbonara?", None),
    LabeledQuery("Chi ha vinto i mondiali di calcio nel 2022?", None),
    LabeledQuery("Qual è la ricetta della pizza margherita?", None),
    LabeledQuery("Quanti pianeti ci sono nel sistema solare?", None),
    LabeledQuery("Consigliami un buon ristorante a Roma", None),
    LabeledQuery("Posso disdire un abbonamento Netflix?", None),
]

ALL_QUERIES: list[LabeledQuery] = ON_TOPIC_QUERIES + OFF_TOPIC_QUERIES
