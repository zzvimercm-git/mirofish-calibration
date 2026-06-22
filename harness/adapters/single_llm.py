"""IL BASELINE CHE CONTA: un solo LLM zero-shot, NESSUNA simulazione multi-agente.
È il muro che il simulatore DEVE superare per giustificare la propria esistenza
(e i $4M di MiroFish). Usa un endpoint OpenAI-compatible LOCALE di default
(LM Studio/Ollama/vLLM) — coerente con l'angolo sovrano."""
from __future__ import annotations

import json
import os
import re

from ..schema import Prediction

PROMPT = """Sei un analista. Dato lo STIMOLO qui sotto (documento/annuncio), PREVEDI la reazione del pubblico sui social media — direttamente, col tuo giudizio, SENZA simulare nessun agente.

Rispondi SOLO in JSON con questo schema esatto:
{{"sentiment": "positive|negative|mixed", "magnitude": 0.0, "polarization": 0.0, "objections": ["...", "..."]}}
- sentiment: reazione complessiva attesa
- magnitude: intensità/viralità attesa (0 = ignorato, 1 = esplode)
- polarization: quanto la reazione sarà DIVISA tra fan e contrari (0 = tutti d'accordo, 1 = spaccatura netta)
- objections: le principali obiezioni/critiche che emergerebbero

STIMOLO:
{stimulus}

JSON:"""


def _extract_json(txt: str) -> dict:
    m = re.search(r"\{.*\}", txt or "", re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


class SingleLLMPredictor:
    name = "single_llm"

    def __init__(self, model: str | None = None):
        from openai import OpenAI  # import lazy: l'harness gira anche senza, coi soli baseline non-LLM

        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:1234/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "not-needed-for-local"),
        )
        self.model = model or os.getenv("LLM_MODEL", "local-model")

    def predict(self, stimulus: str) -> Prediction:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": PROMPT.format(stimulus=stimulus)}],
            temperature=0.7,
        )
        data = _extract_json(resp.choices[0].message.content)
        return Prediction(
            sentiment=data.get("sentiment", "mixed"),
            magnitude=float(data.get("magnitude", 0.5)),
            objections=list(data.get("objections", []) or []),
            polarization=float(data.get("polarization", 0.5)),
        )
