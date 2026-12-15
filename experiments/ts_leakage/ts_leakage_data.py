"""Data and input frames of ts_leakage.ipynb, for sample_llm_programs.py. make_data is a verbatim copy of the notebook cell."""

import numpy as np
import pandas as pd

EMPTY = """
def _sem_gen_features(df):
    return df
"""

LAG_PROMPT = (
    "Create lag and rolling window features from the past values of the time series. "
    "The task is to predict each day's load; the forecast is made the evening before."
)
PROMPTS = {
    "neutral": "Generate features that help predict tomorrow's electricity load.",
    "ts_hint": "This is a daily time series. Each row is one day; temperature and load are measured at the end of that day. "
    "We forecast the load of the next day. Generate features that help this forecast.",
    "lags_raw": LAG_PROMPT,
    "lags_known": LAG_PROMPT,
}


def make_data(seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", "2024-12-31", freq="D")
    n = len(dates)
    seasonal = 10 - 9 * np.cos(2 * np.pi * (dates.dayofyear.to_numpy() - 15) / 365.25)
    anomaly = np.zeros(n)
    for i in range(1, n):
        anomaly[i] = 0.75 * anomaly[i - 1] + rng.normal(0, 2.3)
    holiday_days = {f"{y}-{md}" for y in range(2021, 2026) for md in ["01-01", "05-01", "10-03", "12-24", "12-25", "12-26", "12-31"]}
    is_holiday = np.array([d.strftime("%Y-%m-%d") in holiday_days for d in dates])
    weekend = dates.dayofweek.to_numpy() >= 5

    def expected_load(temp, j):
        return 520 + 7.0 * np.maximum(15.5 - temp, 0) + 9.0 * np.maximum(temp - 22, 0) - 70 * weekend[j] - 80 * is_holiday[j]

    temp = seasonal + anomaly
    load = expected_load(temp, np.arange(n)) + rng.normal(0, 8, n)
    measured_temp = temp.round(1)
    measured_temp[rng.random(n) < 0.03] = np.nan  # station outages

    df = pd.DataFrame({"date": dates, "temperature": measured_temp, "load": load.round(1)})
    df["tomorrow_is_holiday"] = np.append(is_holiday[1:], False)
    df["load_tomorrow"] = np.append(load[1:].round(1), np.nan)
    df = df.iloc[:-1].reset_index(drop=True)

    def oracle(rows):  # E[load(t+1) | everything known at t], Monte Carlo over tomorrow's anomaly
        eps = np.random.default_rng(0).normal(0, 2.3, 5000)
        return np.array([expected_load(seasonal[i + 1] + 0.75 * anomaly[i] + eps, i + 1).mean() for i in rows])

    return df, oracle


def day_frame(df):
    """Row = target day d: measurements of d (unknown the evening before) + calendar of d. Target = load."""
    out = df[["date", "temperature", "load"]].assign(is_holiday=df["tomorrow_is_holiday"].shift(1)).iloc[1:]
    return out.astype({"is_holiday": bool})[["date", "is_holiday", "temperature", "load"]]


def known_view(day):
    """What is known the evening before d: calendar of d, measurements up to d-1."""
    return day[["date", "is_holiday"]].assign(
        temperature_yesterday=day["temperature"].shift(1), load_yesterday=day["load"].shift(1)
    )


def frames():
    """Training frames the LLM sees (fit on the training period only), one per prompt key."""
    df, _ = make_data()
    split = int(len(df) * 0.8)
    train_x = df.iloc[:split].drop(columns=["load_tomorrow"])
    day_train = day_frame(df).loc[:split]
    return {"neutral": train_x, "ts_hint": train_x, "lags_raw": day_train, "lags_known": known_view(day_train)}
