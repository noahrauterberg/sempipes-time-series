"""E6: Where do SemPipes' programs stand, and how much is lost because the operator never sees the target?

Everything goes through the same pipeline (TableVectorizer + HistGradientBoostingRegressor on log1p(Sales)).

    B0            no extra features
    B1            hand-written features (baselines.B1_PROGRAM), as SemPipes would run them (no history)
    B1 + history  same, but the operator sees training rows when computing holdout features
    + T           with sales-history columns added to the data before the pipeline (lags >= 42 days,
                  historical store means). The operator cannot build these: Sales is not in X.
    E4 picked     the program SemPipes' optimiser picked with its default cv=5
    E5 picked     the program the optimiser picked with the time-based CV

Two model sizes, because the holdout ranking of feature sets changed with model capacity:
    small  HistGradientBoostingRegressor defaults (100 trees), as in E2-E5
    large  1000 trees, 63 leaves, learning rate 0.05

Two estimates per row: the 6-week holdout, and the forward CV on the training period (time_blocks:
5 x 6 weeks, less noisy than a single holdout).

    poetry run python -m experiments.rossmann_store_sales.ts_eval.e6_baselines
"""

import json
from pathlib import Path

import pandas as pd

from experiments.rossmann_store_sales.ts_eval.baselines import B0_PROGRAM, B1_PROGRAM, target_history_columns
from experiments.rossmann_store_sales.ts_eval.data import load_rossmann, temporal_split
from experiments.rossmann_store_sales.ts_eval.evaluation import score_program

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "e6"
MODELS = {"small": {}, "large": {"max_iter": 1000, "max_leaf_nodes": 63, "learning_rate": 0.05}}
SCHEMES = ["time_blocks", "holdout", "holdout_with_history"]


def _picked(run_file: Path) -> str:
    programs = [p for p in json.loads(run_file.read_text()) if p["cv_rmspe"] == p["cv_rmspe"]]  # drop NaN
    return min(programs, key=lambda p: p["cv_rmspe"])["code"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, holdout = temporal_split(load_rossmann())
    train_t, holdout_t = target_history_columns(train, holdout)

    programs = {
        "B0": B0_PROGRAM,
        "B1": B1_PROGRAM,
        "E4 picked (cv=5)": _picked(RESULTS / "e4" / "e4_run_default_cv.json"),
        "E5 picked (time CV)": _picked(RESULTS / "e5" / "e5_run_time_blocks.json"),
    }

    rows = []
    for model_name, params in MODELS.items():
        for name, code in programs.items():
            for with_target, (tr, ho) in {False: (train, holdout), True: (train_t, holdout_t)}.items():
                s = score_program(code, tr, ho, schemes=SCHEMES, model_params=params)
                rows.append({"model": model_name, "features": name, "target_history": with_target,
                             "time_blocks_cv": s["time_blocks"], "holdout": s["holdout"],
                             "holdout_with_history": s["holdout_with_history"]})
                print(rows[-1])

    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUT / "e6_results.csv", index=False)
    with pd.option_context("display.width", 200):
        print(table.pivot_table(index=["features", "target_history"], columns="model",
                                values=["time_blocks_cv", "holdout", "holdout_with_history"]).round(4).to_string())


if __name__ == "__main__":
    main()
