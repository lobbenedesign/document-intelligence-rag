"""OpenAI-compatible embedding client (optional).

Requires `pip install openai` and an `OPENAI_API_KEY` — neither is a hard
dependency of this package. Works against any OpenAI-compatible embeddings
endpoint (self-hosted, Azure OpenAI, ...) via `base_url`.
"""

from __future__ import annotations

import os


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", base_url: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "OpenAIEmbedder requires the 'openai' package: pip install openai"
            ) from exc

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    def fit(self, corpus: list[str]) -> None:
        # nothing to fit locally: the embedding space is fixed by the hosted model
        pass

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in response.data]
