"""A plain SemPipes pipeline for Rossmann: one sem_gen_features step, then a gradient-boosted regressor.

Kept deliberately simple so the experiments measure SemPipes, not a tuned Kaggle pipeline.
"""

import numpy as np
import skrub
from sklearn.ensemble import HistGradientBoostingRegressor

import sempipes  # noqa: F401  # pylint: disable=unused-import
from experiments.rossmann_store_sales.ts_eval.data import DATASET_DESCRIPTION, TARGET

NL_PROMPTS = {
    # What a user who does not think about time would write.
    "neutral": "Generate features that help predict the daily sales of a store.",
    # Same request, but stating that this is a forecasting problem.
    "ts_hint": (
        "This is a time series: every row is one store on one day. "
        "Generate features that help forecast a store's daily sales up to 6 weeks ahead."
    ),
}


def sempipes_pipeline(nl_prompt: str = NL_PROMPTS["neutral"], how_many: int = 10, model_params: dict | None = None):
    data = skrub.var("data")

    # log(1 + Sales): squared error on the log scale approximates relative error, which RMSPE measures.
    y = (
        data[TARGET]
        .skb.apply_func(np.log1p)
        .skb.mark_as_y()
        .skb.set_name(TARGET)
        .skb.set_description("daily sales of one store in euros (log1p-transformed)")
    )
    X = data.drop(columns=[TARGET]).skb.mark_as_X().skb.set_description(DATASET_DESCRIPTION)

    X = X.sem_gen_features(nl_prompt=nl_prompt, name="gen_features", how_many=how_many)
    X = X.skb.apply(skrub.TableVectorizer())

    return X.skb.apply(HistGradientBoostingRegressor(random_state=0, **(model_params or {})), y=y)
