"""E3: Does generated code leak future information, and does it need history it will not have?

Three tests on every program from E1 (temperatures 0.4 and 0.7):

    look-ahead     Features computed on training data up to CUT vs on all training data. For rows before
                   CUT the values must be identical; if not, the feature used rows from the future.
    needs-history  Holdout features computed on the holdout alone (what SemPipes' transform() sees at
                   predict time) vs on training + holdout. If they differ, the feature depends on past rows
                   that the stateless operator does not have when predicting.
    cost           Holdout RMSPE without history (SemPipes) and with history, for every program that runs.

Plus a probe: generate programs with `Customers` left in the data. Customers is not in Kaggle's test set,
so a feature built on it cannot be computed at prediction time. Does the LLM avoid it?

    poetry run python -m experiments.rossmann_store_sales.ts_eval.e3_leakage generate   # probe, LLM calls
    poetry run python -m experiments.rossmann_store_sales.ts_eval.e3_leakage analyse
"""

import argparse
from pathlib import Path

import pandas as pd

from experiments.rossmann_store_sales.ts_eval.code_analysis import KEY, _same_values, static_flags
from experiments.rossmann_store_sales.ts_eval.data import TARGET, load_rossmann, reorder, temporal_split
from experiments.rossmann_store_sales.ts_eval.evaluation import HOLDOUT_SCHEMES, SCORER, configure_llm, score_program
from experiments.rossmann_store_sales.ts_eval.pipeline import NL_PROMPTS, sempipes_pipeline
from sempipes.code_generation.safe_exec import safe_exec
from sempipes.inspection.pipeline_summary import summarise_pipeline
from sempipes.operators.sem_gen_features_caafe import LLMFeatureGenerator

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "e3"
PROGRAM_DIRS = {"e1_t0.4": RESULTS / "e1" / "code", "e1_t0.7": RESULTS / "e1_temp0.7" / "code"}
CUT = pd.Timestamp("2015-01-01")
REPS = 3


def _features_by_key(code: str, df: pd.DataFrame) -> pd.DataFrame:
    func = safe_exec(code, variable_to_return="_sem_gen_features")
    out = func(df.copy(deep=True))
    new_cols = [c for c in out.columns if c not in df.columns]
    return out[KEY + new_cols].set_index(KEY).sort_index()


def differing_features(code: str, small: pd.DataFrame, big: pd.DataFrame) -> list[str]:
    """New features whose values for the rows of `small` change when the code sees `big` instead."""
    a = _features_by_key(code, small)
    b = _features_by_key(code, big).loc[a.index]
    return [c for c in a.columns if c in b.columns and not _same_values(a[c], b[c])]


def leakage_tests(code: str, X_train: pd.DataFrame, X_holdout: pd.DataFrame) -> dict:
    row: dict = {}
    try:
        prefix = X_train[X_train["Date"] < CUT]
        row["lookahead_features"] = ";".join(differing_features(code, prefix, X_train))
    except Exception as e:  # pylint: disable=broad-except
        row["lookahead_features"], row["lookahead_error"] = "", f"{type(e).__name__}: {e}"[:150]
    try:
        both = pd.concat([X_train, X_holdout], ignore_index=True)
        row["history_features"] = ";".join(differing_features(code, X_holdout, both))
    except Exception as e:  # pylint: disable=broad-except
        row["history_features"], row["history_error"] = "", f"{type(e).__name__}: {e}"[:150]
    row["uses_lookahead"] = bool(row["lookahead_features"])
    row["needs_history"] = bool(row["history_features"])
    return row


# ---------------------------------------------------------------------------------------- Customers probe


def generate_customers_probe() -> None:
    configure_llm()
    out_dir = OUT / "customers_code"
    out_dir.mkdir(parents=True, exist_ok=True)
    train, _ = temporal_split(load_rossmann(keep_customers=True))
    X = reorder(train.drop(columns=[TARGET]), "as_shipped")

    for prompt_name, nl_prompt in NL_PROMPTS.items():
        summary = summarise_pipeline(sempipes_pipeline(nl_prompt), sempipes_pipeline)
        summary.target_metric = SCORER
        summary.dataset_description += "\nCustomers: number of customers in the store that day."
        for rep in range(REPS):
            path = out_dir / f"as_shipped__{prompt_name}__{rep}.py"
            if path.exists():
                continue
            operator = LLMFeatureGenerator(nl_prompt, 10, _pipeline_summary=summary)
            operator.fit(X)
            path.write_text(operator.generated_code_, encoding="utf-8")
            print(f"wrote {path.name}")


# ----------------------------------------------------------------------------------------------- analyse


def analyse() -> None:
    train, holdout = temporal_split(load_rossmann())
    X_train, X_holdout = train.drop(columns=[TARGET]), holdout.drop(columns=[TARGET])

    rows = []
    for source, folder in PROGRAM_DIRS.items():
        for path in sorted(folder.glob("*.py")):
            code = path.read_text()
            row = {"source": source, "program": path.stem, **leakage_tests(code, X_train, X_holdout)}
            row.update(score_program(code, train, holdout, schemes=HOLDOUT_SCHEMES))
            rows.append(row)
            print(f"{source}/{path.stem}: done")

    table = pd.DataFrame(rows)
    table["history_cost"] = table["holdout"] - table["holdout_with_history"]
    table.to_csv(OUT / "e3_programs.csv", index=False)

    probe = []
    for path in sorted((OUT / "customers_code").glob("*.py")):
        flags = static_flags(path.read_text())
        probe.append({"program": path.stem, "uses_customers": flags["uses_customers"]})
    probe_df = pd.DataFrame(probe)
    probe_df.to_csv(OUT / "e3_customers_probe.csv", index=False)

    runs = table["holdout"].notna()
    print(f"\n{len(table)} programs, {int(runs.sum())} run on the holdout")
    print(f"look-ahead features:  {int(table['uses_lookahead'].sum())} programs")
    print(f"need history:         {int(table['needs_history'].sum())} programs")
    cols = ["source", "program", "lookahead_features", "history_features", "holdout", "holdout_with_history"]
    flagged = table[table["uses_lookahead"] | table["needs_history"]]
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(flagged[cols].to_string(index=False))
    print(f"\nCustomers probe: {int(probe_df['uses_customers'].sum())}/{len(probe_df)} programs use Customers")
    print(probe_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["generate", "analyse"])
    args = parser.parse_args()
    generate_customers_probe() if args.step == "generate" else analyse()  # pylint: disable=expression-not-assigned
