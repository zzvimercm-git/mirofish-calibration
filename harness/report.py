"""Aggrega gli score in Report e rende il report onesto.
Il cuore: 'il sim batte il singolo LLM?' — ora anche sui segnali AGGREGATI
(magnitudo, polarizzazione), dove abbiamo scoperto che vive il valore."""
from __future__ import annotations

from statistics import mean

from .metrics import spearman
from .schema import CaseScore, Report


def build_report(predictor: str, scores: list[CaseScore]) -> Report:
    if not scores:
        return Report(
            predictor=predictor,
            direction_accuracy=0.0,
            mean_objection_recall=0.0,
            mean_objection_precision=0.0,
            magnitude_spearman=None,
            n_cases=0,
            polarization_spearman=None,
            scores=[],
        )
    return Report(
        predictor=predictor,
        direction_accuracy=mean(s.direction_correct for s in scores),
        mean_objection_recall=mean(s.objection_recall for s in scores),
        mean_objection_precision=mean(s.objection_precision for s in scores),
        magnitude_spearman=spearman(
            [s.magnitude_pred for s in scores], [s.magnitude_true for s in scores]
        ),
        n_cases=len(scores),
        polarization_spearman=spearman(
            [s.polarization_pred for s in scores], [s.polarization_true for s in scores]
        ),
        scores=scores,
    )


def _sp(x: float | None) -> str:
    return f"{x:+.2f}" if x is not None else "n/a"


def render(reports: dict[str, Report], sim: str = "mirofish", baseline: str = "single_llm") -> str:
    n = max((r.n_cases for r in reports.values()), default=0)
    out: list[str] = ["# Calibration Report", "", f"Casi valutati: {n}", ""]
    out.append("| Predictor | Direzione | Obj recall | Obj prec | Magnitudo (rank) | Polarizz. (rank) | n |")
    out.append("|---|---|---|---|---|---|---|")
    for name, r in reports.items():
        out.append(
            f"| {name} | {r.direction_accuracy:.0%} | {r.mean_objection_recall:.0%} "
            f"| {r.mean_objection_precision:.0%} | {_sp(r.magnitude_spearman)} "
            f"| {_sp(r.polarization_spearman)} | {r.n_cases} |"
        )
    out.append("")

    out.append("## La domanda che decide tutto")
    sim_ok = sim in reports and reports[sim].n_cases > 0
    base_ok = baseline in reports and reports[baseline].n_cases > 0
    if sim_ok and base_ok:
        s, b = reports[sim], reports[baseline]
        d_dir = s.direction_accuracy - b.direction_accuracy
        d_rec = s.mean_objection_recall - b.mean_objection_recall
        out.append(f"**Il simulatore ({sim}) batte il singolo LLM ({baseline})?**")
        out.append("")
        out.append(f"- Sentiment (direzione): {d_dir:+.0%}")
        out.append(f"- Obiezioni (recall): {d_rec:+.0%}")
        out.append(f"- Magnitudo (rank): sim {_sp(s.magnitude_spearman)} vs baseline {_sp(b.magnitude_spearman)}")
        out.append(f"- **Polarizzazione (rank): sim {_sp(s.polarization_spearman)} vs baseline {_sp(b.polarization_spearman)}**")
        out.append("")
        # Il valore della simulazione vive sui segnali AGGREGATI, non sul sentiment (lì un LLM pareggia).
        def better(a, c):
            return (a is not None) and (c is not None) and (a - c > 0.20)
        agg_win = better(s.magnitude_spearman, b.magnitude_spearman) or better(
            s.polarization_spearman, b.polarization_spearman
        )
        if d_dir > 0 or d_rec > 0.10 or agg_win:
            verdict = "**GO sulla categoria** — il sim aggiunge valore (guarda magnitudo/polarizzazione)."
        else:
            verdict = "**NO-GO** — il sim NON batte il singolo LLM, nemmeno sui segnali aggregati. Pivot."
        out.append(f"Verdetto provvisorio: {verdict}")
    else:
        out.append(
            f"> `{sim}` non ancora eseguito (adapter da implementare). "
            f"Implementa `harness/adapters/mirofish.py` per il verdetto finale. "
            f"Intanto confronta i predictor nella tabella: il segnale interessante è su **magnitudo e polarizzazione**."
        )
    out.append("")
    out.append(
        "> Nota: 3-5 casi danno SEGNALE, non significatività. "
        "Il valore della simulazione (se esiste) vive sui segnali AGGREGATI (magnitudo, polarizzazione), "
        "non sul sentiment — lì un singolo LLM pareggia."
    )
    return "\n".join(out)
