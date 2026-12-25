"""Flujo completo: clasifica una reclamación, busca la normativa y redacta la respuesta con citas.

El resultado tiene uno de tres estados:
- "lista": hay borrador y todas sus citas son literales.
- "revisar": hay borrador, pero se descartó alguna cita, quizá ninguna norma aplica o las citadas no
  resuelven la queja.
- "escalar": no hay borrador; tiene que verla una persona.

Uso: uv run --env-file .env python -m complaints_copilot.copilot "texto, en inglés"
"""

import re
import sys
from dataclasses import dataclass, field
from typing import Any

import joblib
import polars as pl

from complaints_copilot import answer, coverage, embeddings, review
from complaints_copilot.classifier import Classifier
from complaints_copilot.search import Index, law_probabilities

MODEL = "gpt-5.4-mini"
REVIEW_REASON = "Quizá las normas citadas no resuelven la reclamación."


@dataclass
class Result:
    status: str
    product: str
    confidence: float
    reply: str | None = None
    citations: list[dict] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def decide(reply: dict | None, sources: pl.DataFrame, without_law: float) -> dict:
    """Estado, borrador, citas válidas y motivos a partir de lo que devolvió el modelo."""
    if reply is None:
        return {"status": "escalar", "reasons": ["El modelo no dio una respuesta válida."]}
    if not reply["applicable"]:
        return {"status": "escalar",
                "reasons": ["Ninguno de los artículos encontrados resuelve la reclamación."]}
    checked = answer.check(reply, sources)
    citations = [
        {k: c[k] for k in ("citation", "url", "quote")} for c in checked if c["literal"]
    ]
    if not citations:
        return {"status": "escalar", "reasons": ["Ninguna cita coincide con la normativa."]}
    reasons = []
    if dropped := len(checked) - len(citations):
        reasons.append(f"Citas descartadas por no ser literales: {dropped}.")
    if without_law > coverage.THRESHOLD:
        reasons.append(f"Quizá ninguna de las cinco normas aplica ({without_law:.0%}).")
    return {
        "status": "revisar" if reasons else "lista",
        # El modelo a veces añade números de fragmento, como [3], que fuera de aquí no dicen nada.
        "reply": re.sub(r"\s*\[\d+\]", "", reply["answer"]).strip(),
        "citations": citations,
        "reasons": reasons,
    }


@dataclass
class Copilot:
    encoder: embeddings.Encoder
    classifier: Classifier
    index: Index
    detector: Any
    client: Any

    @classmethod
    def load(cls, client: Any = None) -> "Copilot":
        encoder = embeddings.load_encoder()
        return cls(encoder, Classifier.load(), Index.load(encoder),
                   joblib.load(coverage.MODEL_PATH), client or answer.make_client())

    def respond(self, text: str) -> Result:
        if not text.strip():
            raise ValueError("La reclamación está vacía")
        vector = self.encoder([text])
        proba = self.classifier.predict_proba([text], vector)[0]
        without_law = float(coverage.without_law_probability(self.detector, vector)[0])
        sources = self.index.search(
            text, vector[0], answer.SECTIONS,
            laws=law_probabilities(proba, self.classifier.classes),
            per_section=answer.FRAGMENTS_PER_SECTION,
        )
        reply = self.write(text, sources)
        decision = decide(reply, sources, without_law)
        # Solo se revisa lo que se daría por bueno: lo demás ya lo ve una persona.
        if decision["status"] == "lista" and not self.passes_review(text, reply, sources):
            decision |= {"status": "revisar", "reasons": [REVIEW_REASON]}
        return Result(
            product=str(self.classifier.classes[proba.argmax()]),
            confidence=float(proba.max()),
            **decision,
        )

    def write(self, text: str, sources: pl.DataFrame) -> dict | None:
        output_text = self.ask(answer.request(MODEL, text, sources))
        return None if output_text is None else answer.parse(output_text)

    def passes_review(self, text: str, reply: dict, sources: pl.DataFrame) -> bool:
        checked = zip(reply["citations"], answer.check(reply, sources), strict=True)
        cited = sorted({citation["source"] - 1 for citation, c in checked if c["literal"]})
        output_text = self.ask(review.request(MODEL, text, sources[cited]))
        return output_text is not None and review.resolves(output_text)

    def ask(self, request: dict) -> str | None:
        """Respuesta del modelo, o nulo si Azure bloquea el relato: entonces lo ve una persona."""
        from openai import BadRequestError

        try:
            return self.client.responses.create(**request).output_text
        except BadRequestError as error:
            if error.code == "content_filter":
                return None
            raise


def main() -> None:
    text = " ".join(sys.argv[1:])
    if not text.strip():
        raise SystemExit(__doc__)
    result = Copilot.load().respond(text)
    print(f"{result.status.upper()} | {result.product} (confianza {result.confidence:.0%})")
    for reason in result.reasons:
        print(f"- {reason}")
    if result.reply:
        print(f"\n{result.reply}\n")
    for c in result.citations:
        print(f"{c['citation']}: \"{c['quote']}\"\n  {c['url']}")


if __name__ == "__main__":
    main()
