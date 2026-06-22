"""Le 3 metriche della spec + Spearman manuale (zero dipendenze numeriche)."""
from __future__ import annotations

import re

from .schema import Case, CaseScore, Prediction


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


def _objection_match(pred_obj: str, true_obj: str, threshold: float = 0.34) -> bool:
    """Match lessicale (Jaccard sui token). v0: semplice e trasparente.
    TODO opzionale: un LLM-judge matcher è più accurato sul semantico."""
    a, b = _tokens(pred_obj), _tokens(true_obj)
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= threshold


def objection_recall_precision(pred: list[str], true: list[str]) -> tuple[float, float]:
    if not true:
        return (0.0, 0.0)
    matched_true = sum(1 for t in true if any(_objection_match(p, t) for p in pred))
    recall = matched_true / len(true)
    if not pred:
        return (recall, 0.0)
    matched_pred = sum(1 for p in pred if any(_objection_match(p, t) for t in true))
    precision = matched_pred / len(pred)
    return (recall, precision)


def score_case(case: Case, predictor_name: str, pred: Prediction, obj_scorer=None) -> CaseScore:
    # obj_scorer(pred_list, true_list) -> (recall, precision). Default: lessicale.
    scorer = obj_scorer or objection_recall_precision
    rec, prec = scorer(pred.objections, case.ground_truth.objections)
    return CaseScore(
        case_id=case.id,
        predictor=predictor_name,
        direction_correct=(pred.sentiment == case.ground_truth.sentiment),
        objection_recall=rec,
        objection_precision=prec,
        magnitude_pred=pred.magnitude,
        magnitude_true=case.ground_truth.magnitude,
        polarization_pred=pred.polarization,
        polarization_true=case.ground_truth.polarization,
    )


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Correlazione di rango di Spearman, implementata a mano. None se <2 punti o varianza nulla."""
    n = len(xs)
    if n < 2:
        return None

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg_rank = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg_rank
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n))
    dy = sum((ry[i] - my) ** 2 for i in range(n))
    if dx == 0 or dy == 0:
        return None
    return num / (dx ** 0.5 * dy ** 0.5)
