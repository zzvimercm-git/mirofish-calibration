"""Carica i casi, fa girare ogni predictor su ogni caso, raccoglie gli score.
Con runs>1 ripete N volte e MEDIA: ammazza il rumore run-to-run del modello stocastico
(il problema visto coi 5 casi: le metriche di rango saltavano tra una run e l'altra).
Resiliente: se un predictor fallisce, lo salta con un warning."""
from __future__ import annotations

import glob
import os
from statistics import mean

import yaml

from .metrics import score_case
from .schema import Case, CaseScore, GroundTruth


def load_cases(cases_dir: str) -> list[Case]:
    cases: list[Case] = []
    for path in sorted(glob.glob(os.path.join(cases_dir, "*.yaml"))):
        with open(path) as f:
            d = yaml.safe_load(f)
        if not d or d.get("template"):  # salta i file template
            continue
        gt = d["ground_truth"]
        cases.append(
            Case(
                id=d["id"],
                stimulus=d["stimulus"],
                date=str(d.get("date", "")),
                post_cutoff=bool(d.get("post_cutoff", False)),
                ground_truth=GroundTruth(
                    sentiment=gt["sentiment"],
                    magnitude=float(gt["magnitude"]),
                    objections=list(gt["objections"]),
                    polarization=float(gt.get("polarization", 0.5)),
                ),
            )
        )
    return cases


def _average(case_id: str, predictor: str, run_scores: list[CaseScore]) -> CaseScore:
    """Media gli score di N run sullo stesso (caso, predictor)."""
    return CaseScore(
        case_id=case_id,
        predictor=predictor,
        direction_correct=mean(s.direction_correct for s in run_scores),  # frazione di run corrette
        objection_recall=mean(s.objection_recall for s in run_scores),
        objection_precision=mean(s.objection_precision for s in run_scores),
        magnitude_pred=mean(s.magnitude_pred for s in run_scores),       # magnitudo media su N run
        magnitude_true=run_scores[0].magnitude_true,
        polarization_pred=mean(s.polarization_pred for s in run_scores),  # polarizzazione media su N run
        polarization_true=run_scores[0].polarization_true,
    )


def run(cases: list[Case], predictors: dict, obj_scorer=None, runs: int = 1) -> dict[str, list[CaseScore]]:
    results: dict[str, list[CaseScore]] = {name: [] for name in predictors}
    for case in cases:
        for name, predictor in predictors.items():
            run_scores: list[CaseScore] = []
            for r in range(runs):
                try:
                    prediction = predictor.predict(case.stimulus)
                except NotImplementedError as e:
                    print(f"[skip] {name} su {case.id}: {e}")
                    break  # inutile ritentare un adapter non implementato
                except Exception as e:  # endpoint giù, parsing fallito, ecc.
                    print(f"[errore] {name} su {case.id} (run {r + 1}/{runs}): {e}")
                    continue
                run_scores.append(score_case(case, name, prediction, obj_scorer))
            if run_scores:
                results[name].append(_average(case.id, name, run_scores))
    return results
