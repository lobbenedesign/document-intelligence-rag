"""OpenAIEmbedder tests, with the `openai` SDK faked via sys.modules — same
technique as transaction-intelligence-agent/tests/test_openai_client.py, for
the same reason: CI only installs `.[dev]`, not the optional `openai` extra,
and a network call has no place in a unit test."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest


def _install_fake_openai_module(monkeypatch: pytest.MonkeyPatch, embeddings_response):
    class _FakeEmbeddings:
        def create(self, **kwargs):
            return embeddings_response(kwargs)

    class _FakeOpenAI:
        def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
            self.api_key = api_key
            self.base_url = base_url
            self.embeddings = _FakeEmbeddings()

    fake_module = types.ModuleType("openai")
    fake_module.OpenAI = _FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_module)


class TestOpenAIEmbedderErrorHandling:
    def test_raises_clear_error_when_package_is_not_installed(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setitem(sys.modules, "openai", None)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        from docrag.embeddings.openai_embedder import OpenAIEmbedder

        with pytest.raises(RuntimeError, match="pip install openai"):
            OpenAIEmbedder()

    def test_raises_clear_error_when_api_key_is_missing(self, monkeypatch: pytest.MonkeyPatch):
        _install_fake_openai_module(monkeypatch, embeddings_response=lambda kwargs: None)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        from docrag.embeddings.openai_embedder import OpenAIEmbedder

        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            OpenAIEmbedder()


class TestOpenAIEmbedderResponseParsing:
    def test_embed_returns_one_vector_per_input_text(self, monkeypatch: pytest.MonkeyPatch):
        def fake_response(kwargs):
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3]) for _ in kwargs["input"]]
            )

        _install_fake_openai_module(monkeypatch, fake_response)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        from docrag.embeddings.openai_embedder import OpenAIEmbedder

        embedder = OpenAIEmbedder()
        embedder.fit(["irrelevant, fit is a no-op for API embedders"])
        vectors = embedder.embed(["testo uno", "testo due"])

        assert vectors == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
