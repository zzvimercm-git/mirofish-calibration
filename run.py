#!/usr/bin/env python3
"""Entrypoint. Esempi:
  python run.py                                   # solo baseline (gira out-of-the-box)
  python run.py --predictors single_llm,dumb      # esplicito
  python run.py --predictors mirofish,single_llm,dumb   # dopo aver implementato l'adapter
"""
from __future__ import annotations

import argparse
import os
import sys

from harness.report import build_report, render
from harness.runner import load_cases, run


def get_predictor(name: str):
    if name == "dumb":
        from harness.adapters.dumb import DumbPredictor

        return DumbPredictor()
    if name == "single_llm":
        from harness.adapters.single_llm import SingleLLMPredictor

        return SingleLLMPredictor()
    if name == "mini_swarm":
        from harness.adapters.mini_swarm import MiniSwarmPredictor

        return MiniSwarmPredictor(rounds=1)
    if name == "swarm_x":  # swarm CON interazione (2 round)
        from harness.adapters.mini_swarm import MiniSwarmPredictor

        return MiniSwarmPredictor(rounds=2)
    if name == "mirofish":
        from harness.adapters.mirofish import MiroFishPredictor

        return MiroFishPredictor()
    raise SystemExit(f"predictor sconosciuto: {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="La simulazione sociale multi-agente predice la realtà?")
    ap.add_argument("--cases", default="cases")
    ap.add_argument("--predictors", default="single_llm,dumb", help="csv tra: mirofish,mini_swarm,single_llm,dumb")
    ap.add_argument("--obj-judge", default="llm", choices=["llm", "lexical"],
                    help="matcher obiezioni: 'llm' (semantico) o 'lexical' (parole)")
    ap.add_argument("--runs", type=int, default=1,
                    help="ripeti N volte ogni predizione e media (ammazza il rumore run-to-run)")
    ap.add_argument("--out", default="reports/last.md")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    cases = load_cases(args.cases)
    if not cases:
        sys.exit(f"Nessun caso reale in {args.cases}/ (serve almeno 1 .yaml, non il template).")

    names = [n.strip() for n in args.predictors.split(",") if n.strip()]
    predictors = {n: get_predictor(n) for n in names}

    obj_scorer = None
    if args.obj_judge == "llm":
        from harness.judge import LLMObjectionJudge

        obj_scorer = LLMObjectionJudge()

    if args.runs > 1:
        print(f"[runs={args.runs}: ogni predizione ripetuta e mediata per ridurre il rumore]")
    results = run(cases, predictors, obj_scorer=obj_scorer, runs=args.runs)
    reports = {name: build_report(name, scores) for name, scores in results.items()}
    md = render(reports)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(md)
    print(md)
    print(f"\n[report salvato in {args.out}]")


if __name__ == "__main__":
    main()
