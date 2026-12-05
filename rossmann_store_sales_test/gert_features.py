"""Gert's store and calendar features (round 1).

Copied verbatim from gold_standard_gert.ipynb, section 4, so that other notebooks can reuse them.
"""
import numpy as np
import pandas as pd


STORETYPE_CODES = {"a": 0, "b": 1, "c": 2, "d": 3}
ASSORTMENT_CODES = {"a": 0, "b": 1, "c": 2}
PROMOINTERVAL_CODES = {"Jan,Apr,Jul,Oct": 1, "Feb,May,Aug,Nov": 2, "Mar,Jun,Sept,Dec": 3}
STATEHOLIDAY_CODES = {"0": 0, "a": 1, "b": 2, "c": 3}


def log_round(x):
    # Gert rounded some features on the log scale (featrues_from_gert.md); precision 0.1 is our choice
    return np.sign(x) * np.round(np.log1p(np.abs(x)), 1)


def calendar_features(rows):
    d = rows["Date"]
    return pd.DataFrame(
        {
            "day": d.dt.day,
            "dayofweek": rows["DayOfWeek"],
            "dayofyear": d.dt.dayofyear,
            "month": d.dt.month,
            "week": d.dt.isocalendar().week.astype(int),
            "year": d.dt.year,
            "promo": rows["Promo"],
            "schoolholiday": rows["SchoolHoliday"],
            "stateholiday": rows["StateHoliday"].map(STATEHOLIDAY_CODES),
        },
        index=rows.index,
    )


def store_features(rows, stores):
    s = rows[["Store", "Date"]].merge(stores, on="Store", how="left").set_index(rows.index)
    competition_start = pd.to_datetime(
        dict(year=s.CompetitionOpenSinceYear, month=s.CompetitionOpenSinceMonth, day=1), errors="coerce"
    )
    days_in_competition = (s.Date - competition_start).dt.days
    return pd.DataFrame(
        {
            "store": s.Store,
            "storetype": s.StoreType.map(STORETYPE_CODES),
            "assortment": s.Assortment.map(ASSORTMENT_CODES),
            "Promo2": s.Promo2,
            "Promo2SinceWeek": s.Promo2SinceWeek,
            "Promo2SinceYear": s.Promo2SinceYear,
            "promointerval": s.PromoInterval.map(PROMOINTERVAL_CODES).fillna(0),
            "CompetitionDistance": s.CompetitionDistance,
            "rnd_CompetitionDistance": log_round(s.CompetitionDistance),
            "CompetitionOpenSinceMonth": s.CompetitionOpenSinceMonth,
            "CompetitionOpenSinceYear": s.CompetitionOpenSinceYear,
            "daysincompetition_unrounded": days_in_competition,
            "daysincompetition": log_round(days_in_competition),
        },
        index=rows.index,
    )


def shop_aggregates(history):
    sold = history[history.Sales > 0]
    mean_sales = sold.groupby("Store").Sales.mean()
    is_holiday = (sold.SchoolHoliday == 1) | (sold.StateHoliday != "0")
    return pd.DataFrame(
        {
            "shopavg_open": history.groupby("Store").Open.mean(),
            "shopavg_schoolholiday": history.groupby("Store").SchoolHoliday.mean(),
            "shopavg_salespercustomer": sold.groupby("Store").Sales.sum() / sold.groupby("Store").Customers.sum(),
            # Ratios: mean sales on these days / mean sales on all days with sales (our definition)
            "shopsales_promo": sold[sold.Promo == 1].groupby("Store").Sales.mean() / mean_sales,
            "shopsales_holiday": sold[is_holiday].groupby("Store").Sales.mean() / mean_sales,
            "shopsales_saturday": sold[sold.DayOfWeek == 6].groupby("Store").Sales.mean() / mean_sales,
        }
    )


def shop_features(rows, history):
    agg = shop_aggregates(history)
    return rows[["Store"]].merge(agg, left_on="Store", right_index=True, how="left").drop(columns="Store")


def make_features(rows, stores, history):
    feats = pd.concat(
        [calendar_features(rows), store_features(rows, stores), shop_features(rows, history)], axis=1
    )
    assert len(feats) == len(rows) and feats.index.equals(rows.index)
    return feats
