"""OpenAI-compatible generative answer synthesizer (optional).

Requires `pip install openai` and an `OPENAI_API_KEY`. The system prompt
constrains the model to answer only from the supplied chunks and to say so
explicitly when they are insufficient — a second line of defense behind
`RagService`'s similarity-threshold refusal (docs/adr/0002), not a
replacement for it: the threshold check runs before this class is ever
called, on retrieved-but-not-yet-read chunks; this prompt constrains what
the model does with chunks it *has* been shown.
"""

from __future__ import annotations

import os

from docrag.models import RetrievalResult

SYSTEM_PROMPT = (
    "Sei un assistente che risponde a domande su documenti bancari (fogli informativi, "
    "regolamenti, termini e condizioni). Rispondi ESCLUSIVAMENTE sulla base degli estratti "
    "forniti nel contesto. Se gli estratti non contengono l'informazione richiesta, dillo "
    "esplicitamente invece di rispondere con informazioni non presenti nel contesto. "
    "Cita sempre il documento di provenienza fra parentesi quadre. Rispondi in italiano, "
    "in modo conciso."
)


class OpenAIAnswerSynthesizer:
    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "OpenAIAnswerSynthesizer requires the 'openai' package: pip install openai"
            ) from exc

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    def synthesize(self, query: str, results: list[RetrievalResult]) -> str:
        context = "\n\n".join(f"[{r.chunk.document_title}] {r.chunk.text}" for r in results)
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Contesto:\n{context}\n\nDomanda: {query}"},
            ],
        )
        return response.choices[0].message.content or ""
