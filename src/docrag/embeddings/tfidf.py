"""Deterministic, offline embedding client.

This is what `make demo`, the FastAPI service (by default) and the whole
test suite run against — no API key required, fully reproducible vectors.
TF-IDF is not a semantic embedding: it cannot match "istituto di credito"
to "banca" the way a learned embedding model would. It is exactly the
honest trade-off `FakeLLM` makes in transaction-intelligence-agent
(docs/adr/0001 there): reproducible and free by default, upgradeable to a
real model — here `OpenAIEmbedder` — by setting `OPENAI_API_KEY`, without
touching `RagService` or the retriever.

Tokens are stemmed (`text_normalize.tokenize_and_stem`) before being fed to
scikit-learn's vectorizer, so "pago" and "pagamento" land in the same TF-IDF
dimension — see that module's docstring for the concrete retrieval failure
this fixes.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer

from docrag.embeddings.text_normalize import tokenize_and_stem


class TfidfEmbedder:
    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer(
            tokenizer=tokenize_and_stem,
            token_pattern=None,
            lowercase=False,  # tokenize_and_stem already lowercases
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, corpus: list[str]) -> None:
        self._vectorizer.fit(corpus)
        self._fitted = True

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder.fit(corpus) must be called before embed()")
        matrix = self._vectorizer.transform(texts)
        return matrix.toarray().tolist()
