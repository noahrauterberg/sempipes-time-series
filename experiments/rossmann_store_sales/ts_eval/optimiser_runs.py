"""One SemPipes optimiser run (optimise_colopro) on Rossmann, used by E4 (cv=5) and E5 (time split).

Both runs are identical except for the `cv` argument: same data (training period, Kaggle row order),
same prompt (ts_hint), same LLM and temperature, same number of trials.
"""

import json
from pathlib import Path

import sempipes.operators.sem_gen_features_caafe as caafe
from experiments.rossmann_store_sales.ts_eval.data import load_rossmann, reorder, temporal_split
from experiments.rossmann_store_sales.ts_eval.evaluation import CV_SCHEMES, OPERATOR, SCORER, configure_llm
from experiments.rossmann_store_sales.ts_eval.pipeline import NL_PROMPTS, sempipes_pipeline
from sempipes.code_generation.safe_exec import safe_exec
from sempipes.logging import get_logger
from sempipes.optimisers.colopro import optimise_colopro

NUM_TRIALS = 20
PROMPT = "ts_hint"

logger = get_logger()
_validate_on_head = caafe._validate_generated_code  # pylint: disable=protected-access


def _validate_on_head_and_full_data(df, generated_code):
    """SemPipes' check on df.head(100), then the same code on the full training data.

    Deviation from SemPipes as-is, needed to finish a run: code that passes the head(100) check but crashes
    on the full data makes _evolve_operator raise, and optimise_colopro has no error handling, so one such
    program ends the whole run (seen in a smoke test). Rejected here, the LLM retries with the error message.
    """
    result = _validate_on_head(df, generated_code)
    try:
        out = safe_exec(generated_code, variable_to_return="_sem_gen_features")(df.copy(deep=True))
        assert len(out) == len(df), "_sem_gen_features must not change number of rows"
    except Exception as e:
        logger.info(f"FULL_DATA_VALIDATION_REJECTED,{type(e).__name__}")
        raise
    return result


def run_optimiser(cv_scheme: str, out_file: Path, num_trials: int = NUM_TRIALS) -> list[dict]:
    configure_llm()
    caafe._validate_generated_code = _validate_on_head_and_full_data  # pylint: disable=protected-access
    train, _ = temporal_split(load_rossmann())
    train = reorder(train, "as_shipped")  # the order a user gets from Kaggle's train.csv

    def pipeline_definition():
        return sempipes_pipeline(NL_PROMPTS[PROMPT])

    outcomes = optimise_colopro(
        pipeline_definition(),
        num_trials=num_trials,
        scoring=SCORER,
        cv=CV_SCHEMES[cv_scheme](),
        pipeline_definition=pipeline_definition,
        run_name=out_file.stem,
        additional_env_variables={"data": train},
        n_jobs_for_evaluation=5,
        only_optimize_operator=OPERATOR,
    )

    programs = [
        {
            "trial": o.search_node.trial,
            "parent_trial": o.search_node.parent_trial,
            "cv_scheme": cv_scheme,
            "cv_rmspe": -o.score,  # the optimiser maximises -RMSPE
            "code": o.states.get(OPERATOR)["generated_code"],
        }
        for o in outcomes
    ]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(programs, indent=2), encoding="utf-8")
    return programs
