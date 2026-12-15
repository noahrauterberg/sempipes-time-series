"""E1: What does the LLM see, and does that change the features it writes?

sem_gen_features builds its prompt from df.head(10) and checks generated code on df.head(100).
Row order therefore decides whether the LLM ever sees one store over several days.

Grid: 3 row orderings x 2 prompts (neutral / time-series hint) x N repetitions.

    # Step 2: write the prompts only (no LLM calls)
    poetry run python -m experiments.rossmann_store_sales.ts_eval.e1_prompt_view prompts

    # Step 3: generate feature code for every cell of the grid
    poetry run python -m experiments.rossmann_store_sales.ts_eval.e1_prompt_view generate --reps 3

    # Step 4: classify the generated code and print the summary table
    poetry run python -m experiments.rossmann_store_sales.ts_eval.e1_prompt_view analyse
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.rossmann_store_sales.ts_eval.data import ORDERINGS, TARGET, load_rossmann, reorder, temporal_split
from experiments.rossmann_store_sales.ts_eval.evaluation import LLM_MODEL, LLM_TEMPERATURE, SCORER, configure_llm
from experiments.rossmann_store_sales.ts_eval.pipeline import NL_PROMPTS, sempipes_pipeline
from sempipes.inspection.pipeline_summary import summarise_pipeline
from sempipes.operators.sem_gen_features_caafe import LLMFeatureGenerator, _build_prompt_from_df

RESULTS = Path(__file__).resolve().parent / "results" / "e1"
HOW_MANY = 10


def _training_X() -> pd.DataFrame:
    train, _ = temporal_split(load_rossmann())
    return train.drop(columns=[TARGET])


def _summary(nl_prompt: str):
    # The same summary the optimiser computes, so the prompt matches a real SemPipes run.
    summary = summarise_pipeline(sempipes_pipeline(nl_prompt), sempipes_pipeline)
    summary.target_metric = SCORER
    return summary


def write_prompts() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    X = _training_X()
    for prompt_name, nl_prompt in NL_PROMPTS.items():
        summary = _summary(nl_prompt)
        for ordering in ORDERINGS:
            prompt = _build_prompt_from_df(reorder(X, ordering), nl_prompt, HOW_MANY, summary)
            path = RESULTS / f"prompt__{ordering}__{prompt_name}.txt"
            path.write_text(prompt, encoding="utf-8")
            print(f"wrote {path.relative_to(Path.cwd())}")


def generate(reps: int, model: str, temperature: float) -> None:
    configure_llm(temperature, model)
    out_dir = RESULTS / "code"
    out_dir.mkdir(parents=True, exist_ok=True)
    X = _training_X()

    for prompt_name, nl_prompt in NL_PROMPTS.items():
        summary = _summary(nl_prompt)
        for ordering in ORDERINGS:
            X_ordered = reorder(X, ordering)
            for rep in range(reps):
                path = out_dir / f"{ordering}__{prompt_name}__{rep}.py"
                if path.exists():
                    print(f"skip {path.name} (exists)")
                    continue
                operator = LLMFeatureGenerator(nl_prompt, HOW_MANY, _pipeline_summary=summary)
                operator.fit(X_ordered)  # one LLM conversation, validated on X_ordered.head(100)
                path.write_text(operator.generated_code_, encoding="utf-8")
                print(f"wrote {path.name}")

    (RESULTS / "generation_config.json").write_text(
        json.dumps({"model": model, "temperature": temperature, "reps": reps, "how_many": HOW_MANY}, indent=2)
    )


def analyse() -> None:
    # Imported here so the prompts/generate steps work before step 4 exists.
    from experiments.rossmann_store_sales.ts_eval.code_analysis import (  # pylint: disable=import-outside-toplevel
        analyse_code,
    )

    X = _training_X()
    rows = []
    for path in sorted((RESULTS / "code").glob("*.py")):
        ordering, prompt_name, rep = path.stem.split("__")
        rows.append(
            {"ordering": ordering, "prompt": prompt_name, "rep": int(rep), **analyse_code(path.read_text(), X)}
        )

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "e1_programs.csv", index=False)

    flags = [c for c in table.columns if c.startswith("uses_")]
    summary = table.groupby(["prompt", "ordering"])[flags + ["n_new_features"]].mean().round(2)
    summary.to_csv(RESULTS / "e1_summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("prompts")
    gen = sub.add_parser("generate")
    gen.add_argument("--reps", type=int, default=3)
    gen.add_argument("--model", default=LLM_MODEL)
    gen.add_argument("--temperature", type=float, default=LLM_TEMPERATURE)
    sub.add_parser("analyse")
    args = parser.parse_args()

    if args.step == "prompts":
        write_prompts()
    elif args.step == "generate":
        generate(args.reps, args.model, args.temperature)
    else:
        analyse()
