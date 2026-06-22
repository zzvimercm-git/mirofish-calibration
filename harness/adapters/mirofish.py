"""SIM-UNDER-TEST. Wrappa MiroFish-offline esistente.

>>> QUESTO è l'UNICO vero pezzo di integrazione da scrivere il primo weekend. <<<
Tutto il resto dell'harness gira già senza di lui (con --predictors single_llm,dumb).

Il lavoro di sabato (TODO):
  1. Installa MiroFish-offline (nikmcfly/MiroFish-Offline: OASIS/CAMEL-AI + Ollama locale).
  2. In predict(): passa `stimulus` al motore, fallo girare, prendi il report finale.
  3. Mappa il report MiroFish -> Prediction:
       - sentiment complessivo sim   -> Prediction.sentiment ("positive|negative|mixed")
       - volume/intensità sim        -> Prediction.magnitude (normalizza a 0-1)
       - temi/obiezioni emersi        -> Prediction.objections (lista di stringhe)
  4. Costo: poche centinaia di agenti bastano per il SEGNALE. Non serve scala.

Finché non è implementato solleva NotImplementedError: l'harness lo salta in modo
pulito e gira coi soli baseline, così validi PRIMA la pipeline.
"""
from __future__ import annotations

from ..schema import Prediction


class MiroFishPredictor:
    name = "mirofish"

    def __init__(self, config: dict | None = None):
        self.config = config or {}

    def predict(self, stimulus: str) -> Prediction:
        # --- INIZIO PEZZO DA SCRIVERE ---
        raise NotImplementedError(
            "Integra MiroFish-offline qui (vedi i TODO in cima al file). "
            "Intanto gira: python run.py --predictors single_llm,dumb"
        )
        # report = mirofish_offline.run(document=stimulus, n_agents=200, ...)
        # return Prediction(
        #     sentiment=_map_sentiment(report),
        #     magnitude=_normalize_volume(report),
        #     objections=_extract_themes(report),
        # )
        # --- FINE PEZZO DA SCRIVERE ---
