"""Reference feature sets.

B0  no extra features: the pipeline's TableVectorizer still splits Date into year/month/day.
B1  hand-written features in the same `_sem_gen_features` format the LLM writes, so they can be scored
    exactly like an LLM program. They follow the ideas of the top Rossmann solutions that only need the
    operator's input columns. Several depend on each store's history (promo block, holiday distances).
target_history_columns  features built from past *sales*, which the operator never sees because the
    target is not part of X. Every value only uses sales at least HORIZON days before the row's date, so
    the same features can be computed for every day of a 42-day forecast.
"""

import numpy as np
import pandas as pd

from experiments.rossmann_store_sales.ts_eval.data import TARGET
from experiments.rossmann_store_sales.ts_eval.evaluation import EMPTY_PROGRAM

B0_PROGRAM = EMPTY_PROGRAM

B1_PROGRAM = '''
def _sem_gen_features(df):
    import numpy as np
    import pandas as pd

    out = df.copy()
    date = out["Date"]
    out["year"] = date.dt.year
    out["month"] = date.dt.month
    out["day"] = date.dt.day
    out["week_of_year"] = date.dt.isocalendar().week.astype(int).to_numpy()
    out["day_of_year"] = date.dt.dayofyear

    # Months since the nearest competitor opened (NaN if unknown, 0 before it opened).
    months = 12 * (out["year"] - out["CompetitionOpenSinceYear"]) + (out["month"] - out["CompetitionOpenSinceMonth"])
    out["competition_open_months"] = months.clip(lower=0)

    # Weeks since the store joined Promo2, and whether this month is a Promo2 restart month.
    weeks = 52 * (out["year"] - out["Promo2SinceYear"]) + (out["week_of_year"] - out["Promo2SinceWeek"])
    out["promo2_weeks"] = weeks.where(out["Promo2"] == 1).clip(lower=0)
    abbr = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
            7: "Jul", 8: "Aug", 9: "Sept", 10: "Oct", 11: "Nov", 12: "Dec"}
    restart = [isinstance(iv, str) and abbr[m] in iv.split(",") for iv, m in zip(out["PromoInterval"], out["month"])]
    out["promo2_restart_month"] = (np.array(restart) & (out["promo2_weeks"].fillna(-1) >= 0)).astype(int)

    # History-dependent features: computed per store in date order, written back by index (row order kept).
    s = out.sort_values(["Store", "Date"])
    store = s["Store"]

    # Calendar days since the current promo / no-promo block started.
    block = (s["Promo"] != s.groupby("Store")["Promo"].shift()).cumsum()
    out.loc[s.index, "days_in_promo_block"] = (s["Date"] - s.groupby(block)["Date"].transform("min")).dt.days

    # Days since the last and until the next holiday the store had (capped at 60).
    for col in ["StateHoliday", "SchoolHoliday"]:
        holiday_date = s["Date"].where(s[col].astype(str) != "0")
        last = holiday_date.groupby(store).ffill()
        nxt = holiday_date.groupby(store).bfill()
        out.loc[s.index, f"days_since_{col}"] = (s["Date"] - last).dt.days.clip(upper=60)
        out.loc[s.index, f"days_until_{col}"] = (nxt - s["Date"]).dt.days.clip(upper=60)

    return out
'''

HORIZON = 42
LAGS = [42, 49, 56, 63, 364]


def _asof_lookup(left: pd.DataFrame, right: pd.DataFrame, by: list[str], value: str) -> pd.Series:
    """For each row of `left`, the latest `value` of `right` (same `by` keys) dated on or before lookup_date."""
    merged = pd.merge_asof(
        left.sort_values("lookup_date").reset_index(),
        right.sort_values("Date"),
        left_on="lookup_date",
        right_on="Date",
        by=by,
        direction="backward",
        suffixes=("", "_hist"),
    ).set_index("index")
    return merged[value].reindex(left.index)


def target_history_columns(train: pd.DataFrame, holdout: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add sales-history features to train and holdout. Holdout sales are hidden while computing them."""
    both = pd.concat([train.assign(_part="train"), holdout.assign(_part="holdout")], ignore_index=True)
    known = both[[ "Store", "Date", "DayOfWeek", "Promo"]].copy()
    known["log_sales"] = np.log1p(both[TARGET].where(both["_part"] == "train"))

    feats = pd.DataFrame(index=both.index)
    by_store_date = known.set_index(["Store", "Date"])["log_sales"]
    for lag in LAGS:
        keys = pd.MultiIndex.from_arrays([both["Store"], both["Date"] - pd.Timedelta(days=lag)])
        feats[f"sales_lag_{lag}"] = by_store_date.reindex(keys).to_numpy()

    left = both[["Store", "DayOfWeek", "Promo"]].assign(lookup_date=both["Date"] - pd.Timedelta(days=HORIZON))
    hist = known.dropna(subset=["log_sales"]).sort_values(["Store", "Date"])
    for by, name in [(["Store"], "store_mean"), (["Store", "DayOfWeek"], "store_dow_mean"),
                     (["Store", "Promo"], "store_promo_mean")]:
        h = hist.copy()
        h[name] = h.groupby(by)["log_sales"].transform(lambda x: x.expanding().mean())
        feats[f"hist_{name}"] = _asof_lookup(left, h[by + ["Date", name]], by, name)

    # Mean of the 28 calendar days ending HORIZON days ago (closed days are skipped).
    daily = hist.set_index("Date").groupby("Store")["log_sales"].apply(
        lambda x: x.asfreq("D").rolling(28, min_periods=1).mean()
    )
    daily = daily.rename("roll28").reset_index()
    feats["hist_roll28"] = _asof_lookup(left[["Store", "lookup_date"]], daily, ["Store"], "roll28")

    both = pd.concat([both, feats], axis=1)
    train_out = both[both["_part"] == "train"].drop(columns="_part").reset_index(drop=True)
    holdout_out = both[both["_part"] == "holdout"].drop(columns="_part").reset_index(drop=True)
    return train_out, holdout_out
