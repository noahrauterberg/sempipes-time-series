"""E4: Does the optimiser's score rank programs the way the real future does?

The optimiser keeps the program with the best cross-validation score. That only works if the CV score
orders programs like their performance on data from the future. Here a pool of programs is scored under
every CV scheme and on the real 6-week holdout, and each scheme is compared with the holdout.

Pool: E1 programs (both temperatures), every program of an optimiser run with SemPipes' default cv=5,
and the baselines B0 and B1.

Per scheme:
    optimism   mean(holdout RMSPE - scheme RMSPE). Positive: the scheme promises more than the future delivers.
    spearman   rank correlation with the holdout across programs (1 = same order).
    kendall    the same with Kendall's tau (more robust for small pools).
    regret     holdout RMSPE of the program the scheme would pick, minus the best holdout RMSPE in the pool.
Reference:
    halves     the same statistics between the first and last 3 weeks of the holdout: how well the
               "truth" agrees with itself. No CV scheme can be expected to beat this.

    poetry run python -m experiments.rossmann_store_sales.ts_eval.e4_cv_fidelity optimise   # LLM calls
    poetry run python -m experiments.rossmann_store_sales.ts_eval.e4_cv_fidelity rescore
    poetry run python -m experiments.rossmann_store_sales.ts_eval.e4_cv_fidelity analyse
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau, spearmanr

from experiments.rossmann_store_sales.ts_eval.baselines import B0_PROGRAM, B1_PROGRAM
from experiments.rossmann_store_sales.ts_eval.data import load_rossmann, reorder, temporal_split
from experiments.rossmann_store_sales.ts_eval.evaluation import ALL_SCHEMES, CV_SCHEMES, score_program
from experiments.rossmann_store_sales.ts_eval.optimiser_runs import run_optimiser

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "e4"
RUN_FILE = OUT / "e4_run_default_cv.json"


def program_pool() -> list[dict]:
    pool = [{"source": "baseline", "program": "B0", "code": B0_PROGRAM},
            {"source": "baseline", "program": "B1", "code": B1_PROGRAM}]
    for source, folder in {"e1_t0.4": RESULTS / "e1" / "code", "e1_t0.7": RESULTS / "e1_temp0.7" / "code"}.items():
        pool += [{"source": source, "program": p.stem, "code": p.read_text()} for p in sorted(folder.glob("*.py"))]
    for entry in json.loads(RUN_FILE.read_text()):
        pool.append({"source": "e4_run", "program": f"trial_{entry['trial']}", "code": entry["code"]})

    seen, unique = set(), []
    for entry in pool:  # the optimiser's root trial is the empty program, identical to B0
        if entry["code"].strip() not in seen:
            seen.add(entry["code"].strip())
            unique.append(entry)
    return unique


def rescore() -> None:
    train, holdout = temporal_split(load_rossmann())
    train = reorder(train, "as_shipped")  # same row order the optimiser used, so kfold_default matches it
    out_file = OUT / "e4_scores.jsonl"  # one JSON object per program: failed programs add *_error keys
    done = {json.loads(line)["program_id"] for line in out_file.read_text().splitlines()} if out_file.exists() else set()

    for entry in program_pool():
        program_id = f"{entry['source']}/{entry['program']}"
        if program_id in done:
            continue
        row = {"program_id": program_id, "source": entry["source"], **score_program(entry["code"], train, holdout)}
        with out_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({k: None if v != v else v for k, v in row.items()}) + "\n")  # NaN -> null
        print(program_id, {k: round(row[k], 4) for k in ALL_SCHEMES if isinstance(row.get(k), float)})


def _compare(scores: pd.Series, truth: pd.Series) -> dict:
    ok = scores.notna() & truth.notna()
    s, t = scores[ok], truth[ok]
    picked = s.idxmin()
    return {
        "n_programs": int(ok.sum()),
        "optimism": round(float((t - s).mean()), 4),
        "spearman": round(float(spearmanr(s, t).statistic), 3),
        "kendall": round(float(kendalltau(s, t).statistic), 3),
        "picked_program": picked,
        "regret": round(float(t[picked] - t.min()), 4),
    }


def analyse() -> None:
    table = pd.read_json(OUT / "e4_scores.jsonl", lines=True).set_index("program_id")
    table.to_csv(OUT / "e4_scores.csv")
    print(f"{len(table)} programs scored; failures per scheme:")
    print(table[ALL_SCHEMES].isna().sum().to_string())

    rows = [{"scheme": name, **_compare(table[name], table["holdout"])} for name in CV_SCHEMES]
    rows.append({"scheme": "halves (h1 vs h2)", **_compare(table["holdout_h1"], table["holdout_h2"])})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "e4_summary.csv", index=False)

    best = table["holdout"].idxmin()
    print(f"\nbest program on the holdout: {best} ({table.loc[best, 'holdout']:.4f})")
    with pd.option_context("display.width", 200):
        print(summary.to_string(index=False))

    cols = list(CV_SCHEMES) + ["holdout", "holdout_with_history"]
    print("\nper source (median RMSPE):")
    print(table.groupby("source")[cols].median().round(4).to_string())
    print("\nall programs, sorted by holdout:")
    print(table.sort_values("holdout")[cols].round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["optimise", "rescore", "analyse"])
    args = parser.parse_args()
    if args.step == "optimise":
        run_optimiser("kfold_default", RUN_FILE)
    elif args.step == "rescore":
        rescore()
    else:
        analyse()
