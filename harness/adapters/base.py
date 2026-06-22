"""Contratto comune: un Predictor prende uno stimolo e produce una Prediction.
Il simulatore e i baseline sono intercambiabili — è ciò che rende l'harness onesto."""
from __future__ import annotations

from typing import Protocol

from ..schema import Prediction


class Predictor(Protocol):
    name: str

    def predict(self, stimulus: str) -> Prediction:
        ...
