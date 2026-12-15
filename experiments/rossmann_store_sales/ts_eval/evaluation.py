"""Shared scoring for E2-E6: the metric, the LLM settings, the CV schemes, and scoring one feature program.

A "program" is the source of a `_sem_gen_features(df)` function, as sem_gen_features generates it.
Scoring a program plugs it into the pipeline as the operator's prefitted state, so no LLM is called.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import skrub
from dotenv import load_dotenv
from sklearn.metrics import make_scorer
from sklearn.model_selection import KFold

import sempipes
from experiments.rossmann_store_sales.ts_eval.data import TARGET
from experiments.rossmann_store_sales.ts_eval.pipeline import sempipes_pipeline

LLM_MODEL = "qwen3-coder-next"
LLM_TEMPERATURE = 0.4

OPERATOR = "gen_features"
EMPTY_PROGRAM = "def _sem_gen_features(df):\n    return df\n"


def configure_llm(temperature: float = LLM_TEMPERATURE, model: str = LLM_MODEL) -> None:
    # sempipes loads .env relative to the working directory in some launch modes; the runner starts in results/.
    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
    sempipes.update_config(
        llm_for_code_generation=sempipes.academiccloud_llm(model, temperature=temperature, num_retries=5),
    )


# ---------------------------------------------------------------------------------------------- metric


def rmspe(y_true, y_pred) -> float:
    """Root mean squared percentage error, the Rossmann Kaggle metric. Rows with zero sales are skipped."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true > 0
    return float(np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2)))


def neg_rmspe_from_log(y_true_log, y_pred_log) -> float:
    """The pipeline predicts log1p(Sales). Higher is better, as the optimiser maximises the score."""
    return -rmspe(np.expm1(y_true_log), np.expm1(y_pred_log))


SCORER = make_scorer(neg_rmspe_from_log)


# ------------------------------------------------------------------------------------------ CV schemes


class DateBlockSplit:
    """Forward-chaining CV by date: validate on consecutive blocks of days, train only on earlier days.

    With n_splits=5 and block_days=42, the folds validate on the last 5 six-week blocks before the
    holdout, each time training on everything before that block. This mimics the real task: train on
    the past, predict the next 6 weeks.
    """

    def __init__(self, n_splits: int = 5, block_days: int = 42, gap_days: int = 0):
        self.n_splits = n_splits
        self.block_days = block_days
        self.gap_days = gap_days

    def get_n_splits(self, X=None, y=None, groups=None):  # pylint: disable=unused-argument
        return self.n_splits

    def split(self, X, y=None, groups=None):  # pylint: disable=unused-argument
        dates = pd.to_datetime(X["Date"]).to_numpy()
        last = dates.max()
        day = np.timedelta64(1, "D")
        for k in reversed(range(self.n_splits)):
            val_end = last - k * self.block_days * day
            val_start = val_end - (self.block_days - 1) * day
            train_idx = np.flatnonzero(dates < val_start - self.gap_days * day)
            val_idx = np.flatnonzero((dates >= val_start) & (dates <= val_end))
            yield train_idx, val_idx

    def __repr__(self):
        return f"DateBlockSplit(n_splits={self.n_splits}, block_days={self.block_days}, gap_days={self.gap_days})"


# What each scheme is, in one line:
#   kfold_default   cv=5 as optimise_colopro passes it: unshuffled KFold over rows in the given order
#   kfold_shuffled  KFold with shuffling: the i.i.d. assumption, rows from all dates in every fold
#   time_blocks     DateBlockSplit: train on the past, validate on the following 6 weeks
CV_SCHEMES = {
    "kfold_default": lambda: 5,
    "kfold_shuffled": lambda: KFold(5, shuffle=True, random_state=0),
    "time_blocks": DateBlockSplit,
}
#   holdout               fit on all training data, predict the real 6-week holdout (SemPipes' predict path:
#                         the operator only sees the holdout rows)
#   holdout_with_history  same fitted model, but the operator sees training + holdout rows at predict time
HOLDOUT_SCHEMES = ["holdout", "holdout_with_history"]
ALL_SCHEMES = list(CV_SCHEMES) + HOLDOUT_SCHEMES


# ------------------------------------------------------------------------------------- program scoring


def _env(pipeline, data: pd.DataFrame, code: str) -> dict:
    env = pipeline.skb.get_data()
    env["data"] = data
    env[f"sempipes_prefitted_state__{OPERATOR}"] = {"generated_code": code}
    return env


HOLDOUT_SPLIT = pd.Timestamp("2015-07-11")  # first and last 3 weeks of the holdout, to measure its noise


def score_program(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    code: str,
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    schemes=ALL_SCHEMES,
    n_jobs: int = 5,
    model_params: dict | None = None,
) -> dict:
    """RMSPE of one program under each scheme (lower is better). NaN plus an error message if it fails.

    The "holdout" scheme also reports holdout_h1 / holdout_h2: the same predictions scored on the first
    and the last 3 weeks separately. How well these two agree is the ceiling for any CV scheme in E4.
    """
    pipeline = sempipes_pipeline(model_params=model_params)
    result: dict = {}
    fitted = None

    for scheme in schemes:
        start = time.time()
        try:
            if scheme in CV_SCHEMES:
                cv = skrub.cross_validate(
                    pipeline.skb.make_learner(fitted=False),
                    _env(pipeline, train, code),
                    cv=CV_SCHEMES[scheme](),
                    scoring=SCORER,
                    n_jobs=n_jobs,
                    error_score="raise",
                )
                result[scheme] = -float(np.mean(cv["test_score"]))
            else:
                if fitted is None:
                    fitted = pipeline.skb.make_learner(fitted=False)
                    fitted.fit(_env(pipeline, train, code))
                if scheme == "holdout":
                    pred_log = fitted.predict(_env(pipeline, holdout, code))
                else:
                    both = pd.concat([train, holdout], ignore_index=True)
                    pred_log = fitted.predict(_env(pipeline, both, code))[len(train) :]
                pred = np.expm1(pred_log)
                result[scheme] = rmspe(holdout[TARGET], pred)
                if scheme == "holdout":
                    first = (holdout["Date"] < HOLDOUT_SPLIT).to_numpy()
                    result["holdout_h1"] = rmspe(holdout[TARGET][first], pred[first])
                    result["holdout_h2"] = rmspe(holdout[TARGET][~first], pred[~first])
        except Exception as e:  # pylint: disable=broad-except
            result[scheme] = np.nan
            result[f"{scheme}_error"] = f"{type(e).__name__}: {e}"[:200]
        result[f"{scheme}_seconds"] = round(time.time() - start, 1)

    return result
