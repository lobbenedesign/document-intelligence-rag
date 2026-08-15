"""OpenAIAnswerSynthesizer tests, `openai` SDK faked via sys.modules — same
technique as test_openai_embedder.py and transaction-intelligence-agent's
test_openai_client.py."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from docrag.models import Chunk, RetrievalResult


def _install_fake_openai_module(monkeypatch: pytest.MonkeyPatch, chat_response):
    class _FakeCompletions:
        def create(self, **kwargs):
            return chat_response(kwargs)

    class _FakeChat:
        def __init__(self) -> None:
            self.completions = _FakeCompletions()

    class _FakeOpenAI:
        def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
            self.api_key = api_key
            self.base_url = base_url
            self.chat = _FakeChat()

    fake_module = types.ModuleType("openai")
    fake_module.OpenAI = _FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_module)


def _result(text: str) -> RetrievalResult:
    chunk = Chunk(
        chunk_id="c1", document_id="d1", document_title="Doc Uno",
        source_type="test", chunk_index=0, text=text,
    )
    return RetrievalResult(chunk=chunk, score=0.5)


class TestOpenAIAnswerSynthesizerErrorHandling:
    def test_raises_clear_error_when_package_is_not_installed(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setitem(sys.modules, "openai", None)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        from docrag.llm.openai_client import OpenAIAnswerSynthesizer

        with pytest.raises(RuntimeError, match="pip install openai"):
            OpenAIAnswerSynthesizer()

    def test_raises_clear_error_when_api_key_is_missing(self, monkeypatch: pytest.MonkeyPatch):
        _install_fake_openai_module(monkeypatch, chat_response=lambda kwargs: None)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        from docrag.llm.openai_client import OpenAIAnswerSynthesizer

        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            OpenAIAnswerSynthesizer()


class TestOpenAIAnswerSynthesizerResponseParsing:
    def test_synthesize_returns_the_model_content(self, monkeypatch: pytest.MonkeyPatch):
        def fake_response(kwargs):
            message = SimpleNamespace(content="Il canone annuo è di 36 euro [Foglio Informativo].")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        _install_fake_openai_module(monkeypatch, fake_response)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        from docrag.llm.openai_client import OpenAIAnswerSynthesizer

        synthesizer = OpenAIAnswerSynthesizer()
        answer = synthesizer.synthesize("Quanto costa?", [_result("Il canone annuo è di 36 euro.")])

        assert answer == "Il canone annuo è di 36 euro [Foglio Informativo]."

    def test_context_chunks_are_included_in_the_user_message(self, monkeypatch: pytest.MonkeyPatch):
        captured: dict = {}

        def fake_response(kwargs):
            captured.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        _install_fake_openai_module(monkeypatch, fake_response)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        from docrag.llm.openai_client import OpenAIAnswerSynthesizer

        synthesizer = OpenAIAnswerSynthesizer()
        synthesizer.synthesize("Quanto costa?", [_result("Testo del chunk di prova.")])

        user_message = captured["messages"][-1]["content"]
        assert "Testo del chunk di prova." in user_message
        assert "Quanto costa?" in user_message
