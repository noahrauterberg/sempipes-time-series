"""E2: Does SemPipes' validation catch broken time-series code?

sem_gen_features accepts generated code once it runs on df.head(100), keeps the row count and keeps the
original columns (_validate_generated_code). Here every program from E1 is first checked on the full data
for real defects, then run through several validation schemes. A scheme "catches" a defect if it rejects
a program that has it.

Defects (ground truth, on the full data):
    crash_train    raises on the full training data
    crash_holdout  raises on the 6-week holdout alone (what transform() sees at predict time)
    reorders_rows  returns rows in a different order than it got them (features get paired with the wrong y)
    no_features    adds no columns (e.g. SemPipes' silent fallback after 5 failed attempts)

Validation schemes:
    head100_as_shipped  SemPipes as-is, data in Kaggle's order (one day, 100 stores)
    head100_by_store    SemPipes as-is, data sorted by store and date (100 days of one store)
    head100_shuffled    SemPipes as-is, data shuffled (100 random rows)
    windows             SemPipes' checks on 10 stores x 30 consecutive days, one stretch per store
    windows_plus        windows + three extra checks: row order kept, at least one new feature,
                        and the code also runs on a later window of other stores on its own

    poetry run python -m experiments.rossmann_store_sales.ts_eval.e2_validation
"""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.rossmann_store_sales.ts_eval.code_analysis import KEY
from experiments.rossmann_store_sales.ts_eval.data import TARGET, load_rossmann, reorder, temporal_split
from sempipes.code_generation.safe_exec import safe_exec
from sempipes.operators.sem_gen_features_caafe import _validate_generated_code

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "e2"
PROGRAM_DIRS = {"e1_t0.4": RESULTS / "e1" / "code", "e1_t0.7": RESULTS / "e1_temp0.7" / "code"}


def _run(code: str, df: pd.DataFrame) -> pd.DataFrame:
    func = safe_exec(code, variable_to_return="_sem_gen_features")
    return func(df.copy(deep=True))


# ------------------------------------------------------------------------------------------ ground truth


def defects(code: str, X_train: pd.DataFrame, X_holdout: pd.DataFrame) -> dict:
    out = {"crash_train": False, "crash_holdout": False, "reorders_rows": False, "no_features": False}
    shuffled = reorder(X_train, "shuffled", seed=1)
    try:
        result = _run(code, shuffled)
        new_cols = [c for c in result.columns if c not in shuffled.columns]
        out["no_features"] = len(new_cols) == 0
        out["reorders_rows"] = len(result) != len(shuffled) or not result[KEY].reset_index(drop=True).equals(
            shuffled[KEY].reset_index(drop=True)
        )
    except Exception:  # pylint: disable=broad-except
        out["crash_train"] = True
    try:
        _run(code, X_holdout)
    except Exception:  # pylint: disable=broad-except
        out["crash_holdout"] = True
    return out


# ------------------------------------------------------------------------------------ validation schemes


def store_windows(X: pd.DataFrame, n_stores: int, days: int, seed: int, from_end: bool = False) -> pd.DataFrame:
    """n_stores random stores, each with `days` consecutive rows, sorted by store and date."""
    rng = np.random.default_rng(seed)
    by_store = reorder(X, "by_store")
    stores = rng.choice(by_store["Store"].unique(), size=n_stores, replace=False)
    parts = []
    for store in stores:
        rows = by_store[by_store["Store"] == store]
        start = len(rows) - days if from_end else int(rng.integers(0, len(rows) - days))
        parts.append(rows.iloc[start : start + days])
    return pd.concat(parts).reset_index(drop=True)


def _sempipes_checks(code: str, sample: pd.DataFrame) -> pd.DataFrame:
    """The three checks of _validate_generated_code, on the whole sample instead of its first 100 rows."""
    result = _run(code, sample)
    assert isinstance(result, pd.DataFrame), "_sem_gen_features must return a DataFrame"
    assert result.shape[0] == sample.shape[0], "_sem_gen_features must not change number of rows"
    assert set(sample.columns).issubset(result.columns), "Not all original columns retained"
    return result


def _extra_checks(code: str, sample: pd.DataFrame, result: pd.DataFrame, later: pd.DataFrame) -> None:
    assert result.index.equals(sample.index) and result[KEY].equals(sample[KEY]), "row order changed"
    assert len(set(result.columns) - set(sample.columns)) > 0, "no new features"
    _sempipes_checks(code, later)  # must also work on unseen rows on their own, as at predict time


def validation_schemes(X_train: pd.DataFrame) -> dict:
    windows = store_windows(X_train, n_stores=10, days=30, seed=0)
    later = store_windows(X_train, n_stores=10, days=30, seed=1, from_end=True)

    def head100(ordering):
        frame = reorder(X_train, ordering)
        return lambda code: _validate_generated_code(frame, code)

    def windows_plus(code):
        result = _sempipes_checks(code, windows)
        _extra_checks(code, windows, result, later)

    return {
        "head100_as_shipped": head100("as_shipped"),
        "head100_by_store": head100("by_store"),
        "head100_shuffled": head100("shuffled"),
        "windows": lambda code: _sempipes_checks(code, windows),
        "windows_plus": windows_plus,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, holdout = temporal_split(load_rossmann())
    X_train, X_holdout = train.drop(columns=[TARGET]), holdout.drop(columns=[TARGET])
    schemes = validation_schemes(X_train)

    rows = []
    for source, folder in PROGRAM_DIRS.items():
        for path in sorted(folder.glob("*.py")):
            code = path.read_text()
            row = {"source": source, "program": path.stem, **defects(code, X_train, X_holdout)}
            for name, check in schemes.items():
                try:
                    check(code)
                    row[f"rejects__{name}"] = False
                except Exception as e:  # pylint: disable=broad-except
                    row[f"rejects__{name}"] = True
                    row[f"reason__{name}"] = f"{type(e).__name__}: {e}"[:150]
            rows.append(row)
            print(f"{source}/{path.stem}: done")

    table = pd.DataFrame(rows)
    defect_cols = ["crash_train", "crash_holdout", "reorders_rows", "no_features"]
    table["defective"] = table[defect_cols].any(axis=1)
    table.to_csv(OUT / "e2_programs.csv", index=False)

    summary = []
    for name in schemes:
        rejects = table[f"rejects__{name}"]
        entry = {"scheme": name}
        for d in defect_cols + ["defective"]:
            n = int(table[d].sum())
            entry[f"caught_{d}"] = f"{int((rejects & table[d]).sum())}/{n}"
        entry["rejected_but_fine"] = f"{int((rejects & ~table['defective']).sum())}/{int((~table['defective']).sum())}"
        summary.append(entry)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(OUT / "e2_summary.csv", index=False)

    print(f"\n{len(table)} programs, {int(table['defective'].sum())} defective")
    print(table[defect_cols].sum().to_string())
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
