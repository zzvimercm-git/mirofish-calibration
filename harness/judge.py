"""LLM-judge per le obiezioni: matching SEMANTICO (anche cross-lingua), non lessicale.
Risolve il problema scoperto stanotte: il matcher a parole dava 0% perché il modello
parafrasa (e a volte risponde in inglese). Una sola chiamata per (predictor, caso)."""
from __future__ import annotations

import json
import os
import re

PROMPT = """Confronta due liste di obiezioni/critiche a un contenuto.
Due voci contano come LA STESSA obiezione se esprimono la stessa lamentela di fondo,
ANCHE se in lingue diverse o con parole diverse.

OBIEZIONI REALI:
{true}

OBIEZIONI PREVISTE:
{pred}

Rispondi SOLO in JSON con due array di booleani:
{{"reali_coperte": [una voce per ogni OBIEZIONE REALE, true se almeno una PREVISTA esprime la stessa lamentela],
  "previste_corrette": [una voce per ogni OBIEZIONE PREVISTA, true se corrisponde a una REALE]}}"""


def _json(txt: str) -> dict:
    m = re.search(r"\{.*\}", txt or "", re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


class LLMObjectionJudge:
    """Callable: (pred_list, true_list) -> (recall, precision). Compatibile con score_case."""

    def __init__(self, model: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("OPENAI_API_KEY", "ollama"),
        )
        self.model = model or os.getenv("LLM_MODEL", "qwen2.5:7b")
        self._cache: dict = {}

    def __call__(self, pred_list: list[str], true_list: list[str]) -> tuple[float, float]:
        if not true_list:
            return (0.0, 0.0)
        if not pred_list:
            return (0.0, 0.0)  # niente da recuperare, niente chiamata
        key = (tuple(pred_list), tuple(true_list))
        if key in self._cache:
            return self._cache[key]

        prompt = PROMPT.format(
            true="\n".join(f"{i+1}. {t}" for i, t in enumerate(true_list)),
            pred="\n".join(f"{i+1}. {p}" for i, p in enumerate(pred_list)),
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            d = _json(resp.choices[0].message.content)
            covered = d.get("reali_coperte", [])
            matched = d.get("previste_corrette", [])
            # validazione lunghezze: se il modello sbaglia formato, fallback lessicale
            if len(covered) != len(true_list) or len(matched) != len(pred_list):
                raise ValueError("formato judge inatteso")
            recall = sum(1 for x in covered if x) / len(true_list)
            precision = sum(1 for x in matched if x) / len(pred_list)
        except Exception as e:
            from .metrics import objection_recall_precision

            print(f"[judge fallback lessicale: {e}]")
            recall, precision = objection_recall_precision(pred_list, true_list)

        self._cache[key] = (recall, precision)
        return (recall, precision)
