"""Mini-simulatore multi-agente. Due modalità:
  rounds=1  -> persona-averaging (ogni agente reagisce in isolamento, poi aggrega)
  rounds>=2 -> INTERAZIONE: gli agenti vedono i commenti altrui e aggiornano la reazione
               (echo chamber / pile-on / polarizzazione emergente). È l'essenza di MiroFish,
               in versione leggera, per testare LA domanda: l'interazione aggiunge valore?

Gira su Ollama locale. Non è MiroFish, ma è il test più economico della sua tesi portante."""
from __future__ import annotations

import json
import os
import re
from collections import Counter

from ..schema import Prediction

PERSONA_GEN = """Genera {n} persone diverse e realistiche che vedrebbero questo contenuto sui social.
Varia eta, valori, scetticismo, interessi. Una persona per riga, formato: "nome — descrizione breve".
CONTENUTO:
{stimulus}
Elenca SOLO le {n} righe, niente altro."""

REACT = """Sei questa persona: {persona}
Reagisci a questo contenuto come faresti davvero sui social: autentico e breve.
CONTENUTO:
{stimulus}
Rispondi SOLO in JSON: {{"sentiment":"positive|negative|mixed","intensity":0.5,"gripe":"la tua obiezione principale, o stringa vuota"}}"""

INTERACT = """Sei questa persona: {persona}
Stai guardando questo contenuto sui social. Hai appena letto questi commenti di altri:
{context}
Alla luce anche di questi commenti, qual e la TUA reazione FINALE? Resta te stesso, ma e normale farsi influenzare dal dibattito.
CONTENUTO:
{stimulus}
Rispondi SOLO in JSON: {{"sentiment":"positive|negative|mixed","intensity":0.5,"gripe":"la tua obiezione principale, o stringa vuota"}}"""


def _json(txt: str) -> dict:
    m = re.search(r"\{.*\}", txt or "", re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _clean(d: dict) -> dict:
    s = d.get("sentiment", "mixed")
    if s not in ("positive", "negative", "mixed"):
        s = "mixed"
    try:
        intensity = float(d.get("intensity", 0.5))
    except Exception:
        intensity = 0.5
    return {"sentiment": s, "intensity": intensity, "gripe": (d.get("gripe") or "").strip()}


class MiniSwarmPredictor:
    name = "mini_swarm"

    def __init__(self, model: str | None = None, n: int | None = None, rounds: int | None = None):
        from openai import OpenAI

        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "ollama"),
        )
        self.model = model or os.getenv("LLM_MODEL", "qwen2.5:7b")
        self.n = n or int(os.getenv("SWARM_PERSONAS", "6"))
        self.rounds = rounds or int(os.getenv("SWARM_ROUNDS", "1"))
        self.sample_k = 4  # quanti commenti altrui vede ogni agente nel round di interazione

    def _chat(self, prompt: str, temp: float = 0.8) -> str:
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temp,
        )
        return r.choices[0].message.content

    def _post(self, r: dict) -> str:
        return f"[{r['sentiment']}] {r['gripe'] or 'nessuna critica particolare'}"

    def predict(self, stimulus: str) -> Prediction:
        personas_txt = self._chat(PERSONA_GEN.format(n=self.n, stimulus=stimulus))
        personas = [ln.strip("-•* ").strip() for ln in personas_txt.splitlines() if ln.strip()][: self.n]

        # Round 1: reazioni in isolamento
        reactions = [_clean(_json(self._chat(REACT.format(persona=p, stimulus=stimulus)))) for p in personas]

        # Round >=2: interazione — ogni agente vede un campione di commenti altrui e aggiorna
        for _ in range(self.rounds - 1):
            posts = [self._post(r) for r in reactions]
            updated = []
            for i, p in enumerate(personas):
                sample = [posts[j] for j in range(len(posts)) if j != i][: self.sample_k]
                ctx = "\n".join(f"- {s}" for s in sample) or "- (nessun commento)"
                updated.append(_clean(_json(self._chat(INTERACT.format(persona=p, stimulus=stimulus, context=ctx)))))
            reactions = updated

        if not reactions:
            return Prediction("mixed", 0.5, [], 0.5)

        sentiments = [r["sentiment"] for r in reactions]
        counts = Counter(sentiments)
        overall = counts.most_common(1)[0][0]
        magnitude = sum(r["intensity"] for r in reactions) / len(reactions)
        gripes = [r["gripe"] for r in reactions if r["gripe"]]
        objections = [g for g, _ in Counter(x.lower() for x in gripes).most_common(5)]
        pos, neg = counts.get("positive", 0), counts.get("negative", 0)
        polarization = (2 * min(pos, neg) / (pos + neg)) if (pos + neg) > 0 else 0.0
        return Prediction(sentiment=overall, magnitude=magnitude, objections=objections, polarization=polarization)
