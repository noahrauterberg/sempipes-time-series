"""E5: Does giving the optimiser a time-based CV improve what it picks?

E4's optimiser run used SemPipes' default cv=5. This run is identical except that the optimiser scores
every candidate with DateBlockSplit (train on the past, validate on the next 6 weeks). Afterwards every
program of both runs is scored on the real holdout.

Per run:
    picked     the program the optimiser would return (best CV score) and its holdout RMSPE
    oracle     the best holdout RMSPE among all programs the run produced
    regret     picked - oracle
    spearman   rank agreement of the run's own CV score with the holdout
    curve      after each trial: holdout RMSPE of the best-so-far program by the run's CV score

    poetry run python -m experiments.rossmann_store_sales.ts_eval.e5_time_split_optimiser optimise   # LLM calls
    poetry run python -m experiments.rossmann_store_sales.ts_eval.e5_time_split_optimiser analyse
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from experiments.rossmann_store_sales.ts_eval.data import load_rossmann, temporal_split
from experiments.rossmann_store_sales.ts_eval.evaluation import HOLDOUT_SCHEMES, score_program
from experiments.rossmann_store_sales.ts_eval.optimiser_runs import run_optimiser

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "e5"
RUNS = {"default_cv": RESULTS / "e4" / "e4_run_default_cv.json", "time_blocks": OUT / "e5_run_time_blocks.json"}


def analyse() -> None:
    train, holdout = temporal_split(load_rossmann())
    rows = []
    for run, path in RUNS.items():
        for entry in json.loads(path.read_text()):
            scores = score_program(entry["code"], train, holdout, schemes=HOLDOUT_SCHEMES)
            rows.append({"run": run, "trial": entry["trial"], "parent_trial": entry["parent_trial"],
                         "cv_rmspe": entry["cv_rmspe"], **scores})
            print(run, entry["trial"], round(entry["cv_rmspe"], 4), round(scores["holdout"], 4))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "e5_trials.csv", index=False)

    summary, curves = [], []
    for run, t in table.groupby("run"):
        t = t.sort_values("trial").reset_index(drop=True)
        valid = t.dropna(subset=["cv_rmspe", "holdout"])
        picked = valid.loc[valid["cv_rmspe"].idxmin()]
        summary.append({
            "run": run,
            "trials": len(t),
            "failed_cv": int(t["cv_rmspe"].isna().sum()),
            "picked_trial": int(picked["trial"]),
            "picked_cv_rmspe": round(picked["cv_rmspe"], 4),
            "picked_holdout": round(picked["holdout"], 4),
            "oracle_holdout": round(valid["holdout"].min(), 4),
            "regret": round(picked["holdout"] - valid["holdout"].min(), 4),
            "root_holdout": round(t.loc[t["trial"] == 0, "holdout"].iloc[0], 4),
            "spearman_cv_vs_holdout": round(float(spearmanr(valid["cv_rmspe"], valid["holdout"]).statistic), 3),
        })
        best_cv, best_holdout = float("inf"), float("nan")
        for _, r in t.iterrows():
            if pd.notna(r["cv_rmspe"]) and r["cv_rmspe"] < best_cv:
                best_cv, best_holdout = r["cv_rmspe"], r["holdout"]
            curves.append({"run": run, "trial": int(r["trial"]), "best_so_far_cv": round(best_cv, 4),
                           "its_holdout": round(best_holdout, 4)})

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(OUT / "e5_summary.csv", index=False)
    curve_df = pd.DataFrame(curves)
    curve_df.to_csv(OUT / "e5_curves.csv", index=False)
    with pd.option_context("display.width", 220):
        print(summary_df.to_string(index=False))
        print(curve_df.pivot(index="trial", columns="run", values=["best_so_far_cv", "its_holdout"]).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["optimise", "analyse"])
    args = parser.parse_args()
    if args.step == "optimise":
        run_optimiser("time_blocks", RUNS["time_blocks"])
    else:
        analyse()
