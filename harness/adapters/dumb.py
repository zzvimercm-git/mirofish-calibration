"""Baseline stupido. Se un predictor 'intelligente' non batte QUESTO, non sa nulla."""
from __future__ import annotations

from ..schema import Prediction


class DumbPredictor:
    name = "dumb"

    def predict(self, stimulus: str) -> Prediction:
        # Predice sempre 'mixed', nessuna obiezione, intensità/polarizzazione medie. Zero intelligenza.
        return Prediction(sentiment="mixed", magnitude=0.5, objections=[], polarization=0.5)
