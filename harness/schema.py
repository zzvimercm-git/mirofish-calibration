"""Schema dati condiviso. Tutto ruota attorno a Prediction vs GroundTruth."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Sentiment = Literal["positive", "negative", "mixed"]


@dataclass
class GroundTruth:
    """La reazione REALE, nota, di un caso storico."""
    sentiment: Sentiment        # reazione complessiva osservata
    magnitude: float            # 0-1: intensità/viralità reale (per la metrica di rango)
    objections: list[str]       # le principali obiezioni/temi REALMENTE emersi
    polarization: float = 0.5   # 0 = consenso, 1 = spaccatura netta tra fan e contrari


@dataclass
class Case:
    id: str
    stimulus: str               # il documento/annuncio dato in input
    date: str                   # data del fatto (per il check anti-memorizzazione)
    post_cutoff: bool           # è avvenuto DOPO il cutoff del modello? (altrimenti misuri memoria)
    ground_truth: GroundTruth


@dataclass
class Prediction:
    """Ciò che produce QUALUNQUE predictor: il simulatore o un baseline."""
    sentiment: Sentiment
    magnitude: float            # 0-1: intensità/viralità prevista
    objections: list[str]       # obiezioni/temi previsti
    polarization: float = 0.5   # 0-1: quanto divisa sarà la reazione (il segnale chiave)


@dataclass
class CaseScore:
    case_id: str
    predictor: str
    direction_correct: bool
    objection_recall: float
    objection_precision: float
    magnitude_pred: float
    magnitude_true: float
    polarization_pred: float = 0.5
    polarization_true: float = 0.5


@dataclass
class Report:
    predictor: str
    direction_accuracy: float
    mean_objection_recall: float
    mean_objection_precision: float
    magnitude_spearman: float | None
    n_cases: int
    polarization_spearman: float | None = None
    scores: list[CaseScore] = field(default_factory=list)
