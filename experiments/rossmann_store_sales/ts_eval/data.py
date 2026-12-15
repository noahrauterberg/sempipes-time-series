"""Shared Rossmann data for the time-series evaluation experiments (E1-E6).

The Kaggle test set predicts 48 days after the end of train.csv, so the holdout here
is the last 6 weeks of train.csv. Everything the pipeline sees comes before that date.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

HOLDOUT_START = pd.Timestamp("2015-06-20")  # last 42 days: 2015-06-20 .. 2015-07-31
TARGET = "Sales"

DATASET_DESCRIPTION = (
    "Daily sales of Rossmann drug stores in Germany. One row per store and day.\n"
    "Store: store id. DayOfWeek: 1=Monday .. 7=Sunday. Date: the day.\n"
    "Open: whether the store was open. Promo: whether the store ran a promo that day.\n"
    "StateHoliday: a=public holiday, b=Easter, c=Christmas, 0=none. "
    "SchoolHoliday: whether public schools were closed.\n"
    "StoreType: a/b/c/d store model. Assortment: a=basic, b=extra, c=extended.\n"
    "CompetitionDistance: metres to the nearest competitor. "
    "CompetitionOpenSinceMonth/Year: when that competitor opened.\n"
    "Promo2: whether the store takes part in a continuing promotion. "
    "Promo2SinceWeek/Year: when it joined. PromoInterval: months in which Promo2 restarts."
)

ORDERINGS = ["as_shipped", "by_store", "shuffled"]


def load_rossmann(n_stores: int = 100, seed: int = 0, keep_customers: bool = False) -> pd.DataFrame:
    """Load train.csv joined with store.csv, open days only, for a stratified sample of stores.

    Rows keep the order of train.csv: newest date first, then by store id.
    """
    train = pd.read_csv(DATA_DIR / "train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
    stores = pd.read_csv(DATA_DIR / "store.csv")

    # Stratified sample: the same share of stores from every StoreType.
    rng = np.random.default_rng(seed)
    frac = n_stores / len(stores)
    sampled = []
    for _, group in stores.groupby("StoreType"):
        k = max(1, round(len(group) * frac))
        sampled.extend(rng.choice(group["Store"].to_numpy(), size=k, replace=False))
    sampled_ids = set(sampled)

    df = train[train["Store"].isin(sampled_ids)]
    # Standard Rossmann filter: closed days have zero sales and are not scored by Kaggle.
    df = df[(df["Open"] == 1) & (df["Sales"] > 0)]
    df = df.merge(stores, on="Store", how="left", sort=False)

    if not keep_customers:
        # Customers is not in Kaggle's test.csv, so a feature built on it cannot be used at predict time.
        df = df.drop(columns=["Customers"])

    return df.reset_index(drop=True)


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into the training period and the 6-week holdout that follows it."""
    is_holdout = df["Date"] >= HOLDOUT_START
    return df[~is_holdout].reset_index(drop=True), df[is_holdout].reset_index(drop=True)


def reorder(df: pd.DataFrame, ordering: str, seed: int = 0) -> pd.DataFrame:
    """Return the same rows in a different order. SemPipes samples with df.head(), so order decides what the LLM sees.

    as_shipped: newest date first, then store id (the order of Kaggle's train.csv)
    by_store:   one store's full history, oldest first, then the next store
    shuffled:   random order
    """
    if ordering == "as_shipped":
        out = df.sort_values(["Date", "Store"], ascending=[False, True], kind="stable")
    elif ordering == "by_store":
        out = df.sort_values(["Store", "Date"], kind="stable")
    elif ordering == "shuffled":
        out = df.sample(frac=1.0, random_state=seed)
    else:
        raise ValueError(f"Unknown ordering: {ordering}")
    return out.reset_index(drop=True)

