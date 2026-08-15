import pytest

from docrag.embeddings.tfidf import TfidfEmbedder


class TestTfidfEmbedder:
    def test_embed_before_fit_raises(self):
        embedder = TfidfEmbedder()
        with pytest.raises(RuntimeError, match="fit"):
            embedder.embed(["testo"])

    def test_embed_returns_one_vector_per_text(self):
        embedder = TfidfEmbedder()
        embedder.fit(["il conto corrente ha un canone", "il mutuo ha una rata mensile"])
        vectors = embedder.embed(["il conto corrente", "il mutuo"])
        assert len(vectors) == 2
        assert len(vectors[0]) == len(vectors[1])  # same fitted vocabulary size

    def test_same_text_embeds_deterministically(self):
        embedder = TfidfEmbedder()
        embedder.fit(["il conto corrente ha un canone annuo"])
        a = embedder.embed(["canone annuo"])
        b = embedder.embed(["canone annuo"])
        assert a == b
