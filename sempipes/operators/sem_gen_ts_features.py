"""sem_gen_ts_features: sem_gen_features for time-series data, without data leakage.

Three layers on top of SemPipes' normal sem_gen_features (LLMFeatureGenerator):
  1. Prompt:   the LLM is told which column is the time, the series and the target, and the rules.
  2. Checker:  every generated code is tested with ts_leakage.find_leaks inside SemPipes' retry loop.
               If it leaks, the explanation goes back to the LLM, which rewrites the code (max_retries times).
  3. Safety net: if every attempt still leaks, we keep the last runnable code, put the rows back in the
               original order and drop only the leaking columns.

Usage (plain estimator, like LLMFeatureGenerator):
    gen = LLMTimeSeriesFeatureGenerator(nl_prompt="...", how_many=5,
                                        target_col="Sales",   # time_col / group_col: found automatically
                                        forbidden_cols="auto")   # or e.g. ("Customers",)
    gen.fit(train_df)
    gen.forbidden_cols_   # the same-day columns that were found (or given)
    features = gen.transform(df)
    gen.attempts_   # what happened in each attempt (for experiments)

Usage in a SemPipes pipeline:
    data.sem_gen_ts_features(nl_prompt="...", name="ts_features",
                             time_col="Date", target_col="Sales", group_col="Store")
"""

import json
import re
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import pandas as pd
import skrub
from skrub import DataOp

from sempipes.code_generation.safe_exec import safe_exec
from sempipes.inspection.pipeline_summary import PipelineSummary
from sempipes.llm.llm import _generate_code_from_messages
from sempipes.logging import get_logger
from sempipes.operators.sem_gen_features_caafe import (
    LLMFeatureGenerator,
    _build_prompt_from_df,
    _validate_generated_code,
)
from sempipes.operators.ts_leakage import (
    TimeSeriesLeakageError,
    code_hints,
    explain,
    find_leaks,
    has_problem,
    leaking_columns,
    suspect_same_day_columns,
)

logger = get_logger()

MAX_SERIES_TO_CHECK = 5  # the checker runs the code several times; a few series are enough
HISTORY_STEPS = 120      # time steps per series kept from fit, so lags work at the start of new data


def describe_steps(times, horizon=1):
    """'one step = 1 day; weekly season = 7 steps ...' plus season-aligned lags that respect the horizon."""
    t = pd.Series(pd.to_datetime(pd.Series(times).dropna().unique())).sort_values()
    if len(t) < 3:
        return ""
    step = t.diff().dropna().median()
    if step <= pd.Timedelta(0):
        return ""
    names = [("year", pd.Timedelta(days=365)), ("week", pd.Timedelta(days=7)), ("day", pd.Timedelta(days=1)),
             ("hour", pd.Timedelta(hours=1))]
    seasons = [(n, int(round(p / step))) for n, p in names if p > step and round(p / step) >= 2]
    if step >= pd.Timedelta(days=1):
        seasons = [(n, k) for n, k in seasons if n in ("week", "year")]
    h = max(1, int(horizon))
    parts = []
    for n, k in seasons[::-1][:3]:
        if k > 5000:
            continue
        lag = -(-h // k) * k                      # smallest multiple of the season that is >= h
        parts.append(f"{n} = {k} steps (same position one {n} back, respecting the horizon: shift({lag}); "
                     f"inside a group of the same position, e.g. same weekday/hour, shift({lag // k}))")
    secs = int(step.total_seconds())
    for unit, n in (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)):
        if secs % n == 0:
            k = secs // n
            step_txt = f"{k} {unit}{'s' if k != 1 else ''}"
            break
    return f"- ONE TIME STEP = {step_txt}. Seasons: " + "; ".join(parts) + ".\n" if parts else \
        f"- ONE TIME STEP = {step_txt}.\n"


_FEATURE_RECIPES = """
HOW TO BUILD STRONG FEATURES (general patterns that work for most forecasting data; use them where they fit):
- Strongest: per-series averages of PAST target values, overall and per season position (e.g. per weekday or
  hour) and per known condition (e.g. promotion yes/no). Build them in this order:
  (1) mask rows that do not represent normal activity (e.g. the series is closed / inactive / zero because of a
      flag) by setting the target to NaN there, (2) shift INSIDE the group by enough steps for the horizon,
      (3) expanding or long rolling mean INSIDE the same group.
  WRONG: shifting by the horizon and then grouping by TODAY's weekday or TODAY's flag (the values then belong to
  another weekday / another condition). For a condition, shift the condition together with the value:
  value.shift(k).where(flag.shift(k) == 1).
- Recent level and trend: rolling means/std of the past target over 1-2 seasons (shifted for the horizon).
- Ratios of the recent level to the long-term per-series average.
- Calendar: day of month, week of year, month, year, position in the season.
- Static per-series attributes (constant within a series): use them as they are, and durations derived from
  them (e.g. months since a start date given in year/month columns).
- Leave NaN where a value is unknown (the model handles NaN); prefer a few strong features to many weak ones.
"""


def _time_rules(time_col, target_col, group_col, forbidden_cols, horizon=1, known_ahead_cols=(), steps_text=""):
    h = max(1, int(horizon))
    group_rule = (f"- The table contains several separate series, one per value of `{group_col}`. Compute every "
                  f"lag and rolling statistic within its own series: df.groupby('{group_col}')[...].\n"
                  if group_col else "")
    forbidden_rule = (f"- These columns are only known at the END of the day, like the target itself: "
                      f"{list(forbidden_cols)}. Treat them like `{target_col}`: only their values from t-{h} or earlier.\n"
                      if forbidden_cols else "")
    ahead_rule = (f"- These columns are KNOWN IN ADVANCE (planned, e.g. opening days, promotions, holidays): "
                  f"{list(known_ahead_cols)}. For them, values of LATER rows of the same series ARE allowed and "
                  f"very useful: value tomorrow / yesterday (shift(-1) / shift(1) per series), days until the next "
                  f"and since the last change, count over the next or last days. This exception is ONLY for these "
                  f"columns.\n" if known_ahead_cols else "")
    return f"""
IMPORTANT: THIS IS TIME-SERIES DATA AND THE TASK IS FORECASTING.
Time column: `{time_col}`. Target (the value we forecast): `{target_col}`.{f" Series id: `{group_col}`." if group_col else ""}
A feature in the row for time t is used to predict `{target_col}` at time t BEFORE it is known.
The code is tested automatically and REJECTED if it breaks one of these rules:
- FORECAST HORIZON: {h} time step(s). The forecast for time t is made {h} step(s) before t, so the newest
  known value of `{target_col}` is the one at t-{h}. Only use .shift(k) with k >= {h}. Apply shift({h}) BEFORE
  rolling/ewm/expanding, e.g. s.shift({h}).rolling(7).mean(). Never use `{target_col}` values newer than t-{h}
  (no ratios, differences or normalisation with them).
- Never use future values: no shift(-k), no center=True, no bfill, no mean/std/min/max over the whole
  column or whole series (use expanding() on shifted values instead).
{steps_text}{group_rule}{forbidden_rule}{ahead_rule}- The rows may NOT be sorted by time. Sort a copy internally if needed, but return the rows in the ORIGINAL
  order with the ORIGINAL index (no reset_index). Days can be missing (e.g. closed days), that is fine.
- Calendar features from `{time_col}` (weekday, month, holidays) and other columns of the SAME row
  (e.g. promotions planned in advance) are allowed.
- Keep `{target_col}` in the returned DataFrame; it is removed later.
- Do NOT use groupby(...).apply(...): its result has a different index and cannot be assigned as a column.
  Use df.groupby(key)[col].shift(k) or df.groupby(key)[col].transform(lambda s: ...) instead.
- Answer with ONE ```python code block and no text outside it.
""" + _FEATURE_RECIPES


_TIME_FORMATS = [
    "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d",
    "%d/%m/%Y", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d.%m.%Y", "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M",
    "%d-%m-%Y", "%m/%d/%Y", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M",
]


def parse_times(values):
    """Text dates -> real datetimes, with ONE format for the whole column.
    (Guessing per value would read 10/03/2004 as 3 October and 13/03/2004 as 13 March in the same column.)
    Day-first formats are tried before month-first ones; if a column fits both (all days <= 12), it is read
    day-first. Returns (datetimes, share parsed)."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return values, 1.0
    text = pd.Series(values).astype(str).str.strip()
    best, best_rate = None, -1.0
    for fmt in _TIME_FORMATS:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        rate = float(parsed.notna().mean())
        if rate >= 0.99:
            return parsed, rate
        if rate > best_rate:
            best, best_rate = parsed, rate
    fallback = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=True)
    rate = float(fallback.notna().mean())
    return (fallback, rate) if rate > best_rate else (best, best_rate)


CALENDAR_COLS = ["_cal_dow", "_cal_month", "_cal_hour"]


def model_table(df, cols, time_col):
    """The input table for a forecasting model: the given columns as numbers, plus calendar columns
    (_cal_dow, _cal_month, _cal_hour) taken from the time column. The calendar is always known in advance,
    so the model never ends up with no columns at all."""
    d = df.copy()
    t = parse_times(d[time_col])[0]
    d["_cal_dow"], d["_cal_month"], d["_cal_hour"] = t.dt.dayofweek.to_numpy(), t.dt.month.to_numpy(), t.dt.hour.to_numpy()
    return d.reindex(columns=cols).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def detect_time_col(df):
    """The column that holds dates/times: a datetime column, or text that parses as dates."""
    found = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if not found:
        for c in df.columns:
            if df[c].dtype == object:
                sample = df[c].dropna().astype(str).head(500)
                if len(sample) and sample.str.contains(r"\d").all() and parse_times(sample)[1] > 0.95:
                    found.append(c)
    if not found:
        raise ValueError("No date/time column found. Pass time_col=... (the column with the dates).")
    return max(found, key=lambda c: df[c].nunique())  # several: take the most detailed one


def detect_group_col(df, time_col, target_col):
    """None if every time appears once (one series). Otherwise the column that, together with the time,
    makes every row unique; if several do, the one with the fewest values (e.g. Store, not a row id)."""
    if not df.duplicated([time_col]).any():
        return None
    candidates = [c for c in df.columns if c not in (time_col, target_col)
                  and not pd.api.types.is_float_dtype(df[c])
                  and 1 < df[c].nunique() < len(df) / 2
                  and not df.duplicated([c, time_col]).any()]
    if not candidates:
        raise ValueError(f"Several rows share the same '{time_col}', but no single column separates the series. "
                         f"Pass group_col=..., or combine the id columns into one, e.g. "
                         f"df['series'] = df['store'].astype(str) + '_' + df['item'].astype(str).")
    return min(candidates, key=lambda c: df[c].nunique())



def is_time_series(df, target_col, min_steps=20, min_regular=0.6, min_autocorr=0.3):
    """Is this table a time series (for forecasting target_col)? Returns (True/False, reasons).

    All four must hold:
      1. there is a date/time column
      2. (series, time) identifies each row: one row per time step and series
      3. the time steps are regular: in most series most gaps between rows are the same (e.g. 1 day)
      4. the target has memory: its value clearly depends on earlier values (autocorrelation at lag 1, 7, 24, ...)
    A table of customers with a sign-up date fails 2 or 4: the date is there, but the rows are independent.
    """
    reasons = {}
    try:
        time_col = detect_time_col(df)
    except ValueError:
        return False, {"time column": "none found"}
    reasons["time column"] = time_col
    if target_col not in df.columns or not pd.api.types.is_numeric_dtype(df[target_col]):
        return False, {**reasons, "target": f"'{target_col}' missing or not numeric"}
    try:
        group_col = detect_group_col(df, time_col, target_col)
    except ValueError:
        return False, {**reasons, "structure": "several rows per time, and no column separates them into series"}
    reasons["series column"] = group_col or "none (one series)"

    d = pd.DataFrame({"t": parse_times(df[time_col])[0].to_numpy(), "y": df[target_col].to_numpy(),
                      "g": df[group_col].to_numpy() if group_col else 0}).dropna(subset=["t"])
    d = d.sort_values(["g", "t"])
    steps = d.groupby("g")["t"].size()
    if steps.median() < min_steps:
        return False, {**reasons, "length": f"only {int(steps.median())} time steps per series (< {min_steps})"}

    gaps = d.groupby("g")["t"].diff().dropna()
    regular = float((gaps == gaps.mode().iloc[0]).mean()) if len(gaps) else 0.0
    reasons["regular steps"] = f"{regular:.0%} of the gaps are {gaps.mode().iloc[0]}" if len(gaps) else "no gaps"

    # memory: the strongest autocorrelation over short and seasonal lags (yesterday, last week, same hour
    # yesterday, ...). Lag 1 alone is not enough: e.g. shops closed on Sundays make lag 1 negative, lag 7 strong.
    ac, best_lag = 0.0, 1
    for lag in [1, 2, 3, 7, 12, 24, 52, 168]:
        if lag > steps.median() / 3:
            break
        y_prev = d.groupby("g")["y"].shift(lag)
        ok = d["y"].notna() & y_prev.notna()
        if ok.sum() > 10 and d.loc[ok, "y"].std() > 0 and y_prev[ok].std() > 0:
            r = float(np.corrcoef(d.loc[ok, "y"], y_prev[ok])[0, 1])
            if r > ac:
                ac, best_lag = r, lag
    reasons["target memory"] = f"autocorrelation {ac:.2f} at lag {best_lag}"

    answer = regular >= min_regular and ac >= min_autocorr
    return answer, reasons


def ask_llm_for_same_day_columns(df, time_col, target_col, group_col):
    """Only the "after" part of ask_llm_about_columns (kept for older scripts)."""
    after, _ = ask_llm_about_columns(df, time_col, target_col, group_col)
    return after


def ask_llm_about_columns(df, time_col, target_col, group_col):
    """Ask the LLM, in ONE call, which columns are only known AFTER the time step (like the target) and which
    are known IN ADVANCE also for future dates (planned schedules, holidays). Returns (after, ahead) as
    {column: reason} dicts, or (None, None) if the LLM gave no usable answer."""
    cols = [c for c in df.columns if c not in (time_col, target_col, group_col)]
    if not cols:
        return {}
    lines = "\n".join(f"- {c} ({df[c].dtype}): samples {df[c].dropna().unique()[:5].tolist()}" for c in cols)
    series = f" and each series `{group_col}`" if group_col else ""
    prompt = (
        f"We forecast `{target_col}` for each time step `{time_col}`{series}. The features for time step t must be "
        f"computed BEFORE t has happened.\n"
        f"For each column below, decide whether its value for time step t is known BEFORE t (calendar values, "
        f"planned promotions, holidays, static attributes, weather forecasts) or only AFTER t has happened "
        f"(measured during t, e.g. number of customers or visitors, or counts that are parts of `{target_col}`).\n"
        f"Columns:\n{lines}\n"
        f"Also decide which columns are known IN ADVANCE FOR FUTURE DATES: values that are planned or fixed "
        f"by the calendar, so that today we already know them for the next weeks (opening schedule / open-closed "
        f"flag, planned promotions, public and school holidays). Measured values (weather, sensors, visitors) "
        f"and static attributes that never change are NOT in this list.\n"
        f'Answer ONLY with JSON: {{"after": {{"<column>": "<short reason>"}}, "ahead": {{"<column>": "<short '
        f'reason>"}}}}. Use empty objects if none.')
    try:
        raw = _generate_code_from_messages([{"role": "user", "content": prompt}])
        answer = json.loads(re.search(r"\{.*\}", raw or "", re.DOTALL).group(0))
        out = []
        for key in ("after", "ahead"):
            part = answer.get(key, {}) or {}
            if isinstance(part, list):
                part = {c: "" for c in part}
            out.append({c: str(r) for c, r in part.items() if c in cols})
        return out[0], out[1]
    except Exception as e:  # pylint: disable=broad-except
        logger.info(f"TS_FEATURES: could not ask the LLM about the columns ({type(e).__name__}: {e})")
        return None, None  # None = no answer (different from "no such columns")


def extract_code(text):
    """Take the first ```python ... ``` block. SemPipes' own unwrap keeps any text written before the
    block (e.g. "I'll fix the index:"), which then fails with a SyntaxError and wastes an attempt."""
    if text is None:
        return ""
    match = re.search(r"```(?:python)?\s*\n(.*?)(?:```|$)", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


_SAFETY_NET = '''

import pandas as pd

_unsafe_sem_gen_features = _sem_gen_features


def _sem_gen_features(df):
    """Safety net added by sem_gen_ts_features: original row order, leaking columns dropped."""
    out = _unsafe_sem_gen_features(df.copy())
    out = out.drop(columns={drop!r}, errors="ignore")
    keys = {keys!r}
    columns = list(out.columns)
    out = out.set_index(keys)
    wanted = pd.MultiIndex.from_frame(df[keys]) if len(keys) > 1 else pd.Index(df[keys[0]])
    out = out.loc[wanted].reset_index()
    out.index = df.index
    return out[columns]
'''


# pylint: disable=too-many-ancestors,too-many-arguments
class LLMTimeSeriesFeatureGenerator(LLMFeatureGenerator):
    def __init__(
        self,
        nl_prompt: str,
        how_many: int,
        time_col: str = "auto",
        target_col: str = "auto",
        group_col: str | None = "auto",
        forbidden_cols: tuple | str = "auto",
        max_attempts: int = 8,
        keep_target: bool = True,
        horizon: int = 1,
        known_ahead_cols: tuple | str = "auto",
        improve_rounds: int = 1,
        eval_mode: str = skrub.eval_mode(),
        _pipeline_summary: PipelineSummary | None | DataOp = None,
        _prefitted_state: dict[str, Any] | DataOp | None = None,
        _memory: list[dict[str, Any]] | DataOp | None = None,
        _inspirations: list[dict[str, Any]] | DataOp | None = None,
    ) -> None:
        super().__init__(nl_prompt, how_many, eval_mode, _pipeline_summary, _prefitted_state, _memory, _inspirations)
        self.time_col = time_col
        self.target_col = target_col
        self.group_col = group_col
        self.forbidden_cols = forbidden_cols
        self.max_attempts = max_attempts
        self.keep_target = keep_target
        self.horizon = horizon
        self.known_ahead_cols = known_ahead_cols
        self.improve_rounds = improve_rounds

    # ------------------------------------------------------------------ helpers
    def _known_ahead(self):
        """Known-in-advance columns, never the target or a same-day (forbidden) column."""
        cols = getattr(self, "known_ahead_cols_", None)
        if cols is None:
            cols = () if isinstance(self.known_ahead_cols, str) else (self.known_ahead_cols or ())
        bad = {getattr(self, "target_col_", None), *getattr(self, "forbidden_cols_", ())}
        return tuple(c for c in cols if c not in bad)

    def _resolve_known_ahead(self, df):
        """known_ahead_cols="auto": columns the LLM calls planned / calendar-fixed (opening schedule, promotions,
        holidays). Extra safety: only low-cardinality columns (flags, categories) that change within a series;
        a measured value (many distinct values) is never accepted as "known in advance"."""
        if not isinstance(self.known_ahead_cols, str):
            return tuple(self.known_ahead_cols or ()), {}
        ahead = getattr(self, "_llm_ahead_", None)
        if ahead is None:
            _, ahead = ask_llm_about_columns(df, self.time_col_, self.target_col_, self.group_col_)
        bad = {self.time_col_, self.target_col_, self.group_col_, *self.forbidden_cols_}
        chosen = {}
        for c, r in (ahead or {}).items():
            if c in bad or c not in df.columns or df[c].nunique(dropna=True) > 12:
                continue
            if self.group_col_ and df.groupby(self.group_col_)[c].nunique(dropna=False).max() <= 1:
                continue                              # static per series: known anyway, nothing to look ahead
            chosen[c] = r
        if chosen:
            msg = "\n".join(f"  - {c}: {r}" for c, r in chosen.items())
            logger.warning(f"TS_FEATURES: these columns are treated as KNOWN IN ADVANCE (their future values may be "
                           f"used, e.g. 'closed tomorrow'). They must also be filled in the data you forecast:\n"
                           f"{msg}\n  Pass known_ahead_cols=() to switch this off.")
        return tuple(chosen), chosen

    def _keys(self):
        return [self.group_col_, self.time_col_] if self.group_col_ else [self.time_col_]

    def _resolve_columns(self, df):
        """time_col / target_col / group_col = "auto": find them, and say what was chosen."""
        target = self.target_col
        if target == "auto":
            summary = self._pipeline_summary
            target = getattr(summary, "target_name", None) if summary is not None else None
            if not target:
                raise ValueError("target_col='auto' needs a SemPipes pipeline with a target (mark_as_y). "
                                 "Otherwise pass target_col=... (the column you want to forecast).")
        if target not in df.columns:
            raise ValueError(f"The target '{target}' is not in the data given to sem_gen_ts_features. Time-series "
                             f"features need the PAST values of the target: apply sem_gen_ts_features BEFORE "
                             f"you drop '{target}' from X.")
        time = detect_time_col(df) if self.time_col == "auto" else self.time_col
        group = detect_group_col(df, time, target) if self.group_col == "auto" else self.group_col
        if "auto" in (self.time_col, self.target_col, self.group_col):
            logger.warning(f"TS_FEATURES: time column '{time}', target '{target}', "
                           f"series column {repr(group) if group else 'none (one series)'}. "
                           f"Pass time_col / target_col / group_col to override.")
        return time, target, group

    def _with_real_times(self, df):
        """Text dates (e.g. "13/03/2004") are turned into real datetimes, so that sorting by time is correct
        everywhere (as text, "01/04/2004" would sort before "13/03/2004")."""
        if pd.api.types.is_datetime64_any_dtype(df[self.time_col_]):
            return df
        times, rate = parse_times(df[self.time_col_])
        if rate < 0.99:
            raise ValueError(f"Only {rate:.0%} of '{self.time_col_}' could be read as dates. Convert the column "
                             f"with pd.to_datetime(..., format=...) first.")
        df = df.copy()
        df[self.time_col_] = times.to_numpy()
        return df

    def _resolve_forbidden(self, df):
        """forbidden_cols="auto": find the same-day columns ourselves (statistics + LLM), and say so."""
        if not isinstance(self.forbidden_cols, str):
            return tuple(self.forbidden_cols), {}
        reasons = {}
        stats = suspect_same_day_columns(df, self.time_col_, self.target_col_, self.group_col_)
        llm, self._llm_ahead_ = ask_llm_about_columns(df, self.time_col_, self.target_col_, self.group_col_)
        for c, r in stats.items():
            # strong evidence alone is enough. The weaker one ("changes move together") also fits real drivers
            # such as temperature, so it only counts if the LLM agrees, or if the LLM gave no answer (caution).
            # An EMPTY LLM answer ("none") is not trusted to clear a column: when in doubt, forbid (safe side).
            weak = "(day-to-day changes)" in r and "rebuilds" not in r
            if weak and llm and c not in llm:
                logger.info(f"TS_FEATURES: '{c}' moves together with the target day to day, but the LLM says it is "
                            f"known in advance, so it stays allowed ({r})")
                continue
            reasons.setdefault(c, []).append(f"statistics: {r}")
        for c, r in (llm or {}).items():
            reasons.setdefault(c, []).append(f"LLM: {r}")
        if reasons:
            msg = "\n".join(f"  - {c}: " + "; ".join(r) for c, r in reasons.items())
            logger.warning(f"TS_FEATURES: these columns look like they are only known at the END of a time step "
                           f"and are treated like the target (only past values allowed):\n{msg}\n"
                           f"  Pass forbidden_cols=(...) to override.")
        else:
            logger.info("TS_FEATURES: no same-day columns found.")
        return tuple(sorted(reasons)), reasons

    def _check_data(self, df):
        """A smaller table for the checker: at most MAX_SERIES_TO_CHECK series."""
        if self.group_col_:
            groups = df[self.group_col_].unique()[:MAX_SERIES_TO_CHECK]
            df = df[df[self.group_col_].isin(groups)]
        return df

    def _find_leaks(self, code, df):
        func = safe_exec(code, variable_to_return="_sem_gen_features")
        return find_leaks(func, self._check_data(df), self.time_col_, self.target_col_,
                          self.group_col_, self.forbidden_cols_, horizon=self.horizon,
                          known_ahead_cols=self._known_ahead())

    # ------------------------------------------------------------------ layer 2: checker in the retry loop
    def _try_to_execute(self, code, df, *args, **kwargs):  # pylint: disable=arguments-differ
        if not getattr(self, "is_time_series_", True):           # not a time series: plain SemPipes
            return super()._try_to_execute(code, df, *args, **kwargs)
        attempt = {"attempt": len(self.attempts_) + 1, "code": code}
        self.attempts_.append(attempt)
        try:
            _validate_generated_code(df, code)  # SemPipes' own checks
        except Exception as e:
            attempt["result"] = f"error: {type(e).__name__}: {e}"
            raise
        new_cols, report = self._find_leaks(code, df)  # our checks
        attempt.update(new_cols=new_cols, report=report)
        if has_problem(report):
            attempt["result"] = "leakage"
            clean = [c for c in new_cols if c not in leaking_columns(report)]
            if report["crash"] is None:
                best = self._last_runnable_
                if best is None or len(clean) >= best[2]:
                    self._last_runnable_ = (code, report, len(clean))
            message = explain(report, self.time_col_, self.target_col_, self.group_col_, self.forbidden_cols_,
                              self.horizon, self._known_ahead())
            hints = code_hints(code, self.time_col_, self.target_col_, self.group_col_, self.horizon,
                               self._known_ahead())
            if hints:
                message += "\nLikely causes in YOUR code:\n- " + "\n- ".join(hints)
            if clean:
                message += f"\nThese columns passed all checks, keep them exactly as they are: {clean}"
            raise TimeSeriesLeakageError(message, report)
        # The checker only uses a few series (for speed). Run the code ONCE on the whole table too, so a value
        # that only appears in other series (e.g. "Sept" in Rossmann's PromoInterval) fails HERE, where the
        # LLM gets the error and can fix it, and not later in transform/predict.
        if self.group_col_ and df[self.group_col_].nunique() > MAX_SERIES_TO_CHECK:
            try:
                safe_exec(code, variable_to_return="_sem_gen_features")(df.copy(deep=True))
            except Exception as e:
                attempt["result"] = f"error on the full table: {type(e).__name__}: {e}"
                raise RuntimeError(
                    f"The code works on a few series but FAILS on the full table: {type(e).__name__}: {e}. "
                    f"Other series contain values the code does not handle (unseen categories, other spellings, "
                    f"missing values). Make it robust, e.g. use dict.get(key, default) instead of dict[key]."
                ) from e
        attempt["result"] = "accepted"
        logger.info(f"TS_FEATURES accepted in attempt {attempt['attempt']}: {new_cols}")

    # ------------------------------------------------------------------ retry loop (like SemPipes' own)
    def _iterative_code_generation(self, *exec_args, prompt: str, **exec_kwargs) -> None:
        """Same idea as IterativeCodeGenEstimator._iterative_code_generation, with two changes:
        better code extraction, and our own number of attempts (max_attempts)."""
        if not getattr(self, "is_time_series_", True):           # not a time series: plain SemPipes
            return super()._iterative_code_generation(*exec_args, prompt=prompt, **exec_kwargs)
        messages = [{"role": "system", "content": self._SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        self._add_memorized_history(messages, self._resolve_target_metric())
        self.generated_code_ = None
        for attempt in range(1, self.max_attempts + 1):
            code = extract_code(_generate_code_from_messages(messages))
            try:
                self._try_to_execute(code, *exec_args, **exec_kwargs)
                self.generated_code_ = code
                return
            except Exception as e:  # pylint: disable=broad-except
                logger.info(f"TS_FEATURES attempt {attempt} rejected: {type(e).__name__}: {str(e)[:300]}")
                messages += self._build_error_feedback_message(code, e)
        logger.error(f"TS_FEATURES: no valid code after {self.max_attempts} attempts.")
        self.generated_code_ = self.empty_state()["generated_code"]

    # ------------------------------------------------------------------ quality: score and improve
    def _score(self, code, df):
        """Fast quality check of accepted feature code on the TRAINING data only: a small model is trained on
        the first 80% of the time range and tested on the last 20%. Returns the validation MAE with and without
        the new features, and how much each new feature matters (MAE increase when it is shuffled)."""
        out = safe_exec(code, variable_to_return="_sem_gen_features")(df.copy(deep=True))
        y = pd.to_numeric(df[self.target_col_], errors="coerce").to_numpy(dtype=float)
        drop = {self.target_col_, *self.forbidden_cols_}

        def numeric(frame):
            X = frame.drop(columns=[c for c in drop if c in frame.columns]).select_dtypes(include=["number", "bool"])
            X = X.astype(float)
            return X.loc[:, X.notna().any()]

        X_all = numeric(out)
        base = [c for c in numeric(df).columns if c in X_all.columns]
        new = [c for c in X_all.columns if c not in df.columns]
        t = pd.to_datetime(df[self.time_col_]).to_numpy()
        cut = np.sort(np.unique(t))[int(len(np.unique(t)) * 0.8)]
        rng = np.random.default_rng(0)
        tr = np.flatnonzero((t < cut) & ~np.isnan(y))
        va = np.flatnonzero((t >= cut) & ~np.isnan(y))
        tr = rng.choice(tr, 200_000, replace=False) if len(tr) > 200_000 else tr
        va = rng.choice(va, 20_000, replace=False) if len(va) > 20_000 else va
        log = bool((y[tr] >= 0).all())

        def fit(cols):
            cols = cols or ["__const__"]
            X = X_all.assign(__const__=0.0)
            m = HistGradientBoostingRegressor(max_iter=150, random_state=0)
            m.fit(X.iloc[tr][cols], np.log1p(y[tr]) if log else y[tr])

            def mae(Xv):
                p = m.predict(Xv)
                return float(np.mean(np.abs(y[va] - (np.expm1(p) if log else p))))
            return mae, X.iloc[va][cols]

        if base:
            fn, Xb = fit(base)
            mae_base = fn(Xb)
        else:
            mae_base = float("nan")
        mae_fn, Xv = fit(base + new)
        mae_new = mae_fn(Xv)
        importance = {}
        for c in new:
            shuffled = Xv.copy()
            shuffled[c] = rng.permutation(shuffled[c].to_numpy())
            importance[c] = mae_fn(shuffled) - mae_new
        return {"mae": mae_new, "mae_base": mae_base, "importance": importance}

    def _improve(self, df, prompt):
        """Up to improve_rounds rounds: tell the LLM how good its features are (validation MAE, importance of each
        feature) and ask for a better version. The new code must pass all checks again, and it is only kept if it
        is clearly better on the validation part; otherwise the previous code stays."""
        best_code = self.generated_code_
        try:
            best = self._score(best_code, df)
        except Exception as e:  # pylint: disable=broad-except
            logger.info(f"TS_FEATURES quality check skipped ({type(e).__name__}: {e})")
            return
        self.scores_.append({"round": 0, "mae": best["mae"], "mae_base": best["mae_base"]})
        logger.info(f"TS_FEATURES quality check: validation MAE {best['mae']:.4g} with the new features, "
                    f"{best['mae_base']:.4g} without them")
        for r in range(1, self.improve_rounds + 1):
            ranked = sorted(best["importance"].items(), key=lambda kv: -kv[1])
            weak = [c for c, v in ranked if v <= 0.002 * best["mae"]]
            table = "\n".join(f"  {c}: MAE +{v:.4g} when shuffled" for c, v in ranked)
            feedback = (
                f"Your code passed all leakage checks. Quality check on the training data (small model, last 20% of "
                f"the time range as validation): MAE {best['mae']:.4g} with your features, {best['mae_base']:.4g} "
                f"without them.\nImportance of your features (higher = more useful):\n{table}\n"
                f"Features that did not help: {weak or 'none'}.\n"
                f"Write an IMPROVED complete function: keep the useful features exactly, remove or replace the useless "
                f"ones, check that each average is built in the correct order (mask, shift inside the group, then "
                f"average inside the group), and add features from the patterns above that are still missing. "
                f"All rules stay the same. Answer with ONE ```python code block.")
            messages = [{"role": "system", "content": self._SYSTEM_PROMPT}, {"role": "user", "content": prompt},
                        {"role": "assistant", "content": f"```python\n{best_code}\n```"},
                        {"role": "user", "content": feedback}]
            new_code = None
            for attempt in range(1, self.max_attempts + 1):
                code = extract_code(_generate_code_from_messages(messages))
                try:
                    self._try_to_execute(code, df)
                    new_code = code
                    break
                except Exception as e:  # pylint: disable=broad-except
                    logger.info(f"TS_FEATURES improvement {r}, attempt {attempt} rejected: "
                                f"{type(e).__name__}: {str(e)[:200]}")
                    messages += self._build_error_feedback_message(code, e)
            if new_code is None:
                logger.info(f"TS_FEATURES improvement {r}: no valid code, keeping the previous one")
                break
            try:
                score = self._score(new_code, df)
            except Exception as e:  # pylint: disable=broad-except
                logger.info(f"TS_FEATURES improvement {r}: quality check failed ({type(e).__name__}), keeping the previous code")
                break
            better = score["mae"] < best["mae"] * 0.995
            self.scores_.append({"round": r, "mae": score["mae"], "mae_base": score["mae_base"], "kept": better})
            logger.info(f"TS_FEATURES improvement round {r}: validation MAE {best['mae']:.4g} -> {score['mae']:.4g} "
                        f"({'kept' if better else 'not better, keeping the previous code'})")
            if not better:
                break
            best, best_code = score, new_code
        self.generated_code_ = best_code

    # ------------------------------------------------------------------ layer 1 + 3
    def fit(self, df: pd.DataFrame, y=None, **fit_params):
        if self._load_prefitted_state():
            return self
        self.attempts_ = []
        self.is_time_series_ = True
        if self.time_col == "auto":
            target = self.target_col if self.target_col != "auto" else \
                getattr(self._pipeline_summary, "target_name", None)
            self.is_time_series_, reasons = is_time_series(df, target)
            info = "; ".join(f"{k}: {v}" for k, v in reasons.items())
            if not self.is_time_series_:
                logger.warning(f"TS_FEATURES: this does NOT look like a time series ({info}). Using the normal "
                               f"sem_gen_features behaviour (no time rules). Pass time_col=... to force time series.")
                self.time_col_ = self.group_col_ = None
                self.target_col_, self.forbidden_cols_, self.forbidden_reasons_ = target, (), {}
                self.history_ = None
                return super().fit(df, y, **fit_params)
            logger.info(f"TS_FEATURES: time series detected ({info})")
        self.time_col_, self.target_col_, self.group_col_ = self._resolve_columns(df)
        df = self._with_real_times(df)
        self.forbidden_cols_, self.forbidden_reasons_ = self._resolve_forbidden(df)
        self.known_ahead_cols_, self.known_ahead_reasons_ = self._resolve_known_ahead(df)
        self._last_runnable_ = None
        self.used_safety_net_ = False

        # layer 1: prompt = SemPipes' prompt (samples in the REAL row order) + our rules
        prompt = _build_prompt_from_df(df, self.nl_prompt, self.how_many,
                                       self._pipeline_summary, self._inspirations)
        prompt += _time_rules(self.time_col_, self.target_col_, self.group_col_, self.forbidden_cols_, self.horizon,
                              self._known_ahead(), describe_steps(df[self.time_col_], self.horizon))

        self._iterative_code_generation(df, prompt=prompt)
        self.scores_ = []
        if any(a.get("result") == "accepted" for a in self.attempts_) and self.improve_rounds > 0:
            self._improve(df, prompt)

        # layer 3: no attempt passed -> repair the last runnable code
        accepted = any(a.get("result") == "accepted" for a in self.attempts_)
        if not accepted and self._last_runnable_ is not None:
            code, report, _ = self._last_runnable_
            repaired = code + _SAFETY_NET.format(drop=leaking_columns(report), keys=self._keys())
            _, report2 = self._find_leaks(repaired, df)
            if not has_problem(report2):
                self.generated_code_ = repaired
                self.used_safety_net_ = True
                logger.info(f"TS_FEATURES safety net: dropped {leaking_columns(report)}, fixed row order")

        # keep the end of each series: new data (e.g. a test period) starts where this data ends,
        # and its first lags / rolling means need these last values
        d = df.sort_values(self._keys())
        if self.group_col_:
            d = d.groupby(self.group_col_).tail(max(HISTORY_STEPS, 3 * int(self.horizon) + 60))
        else:
            d = d.tail(max(HISTORY_STEPS, 3 * int(self.horizon) + 60))
        self.history_ = d.reset_index(drop=True)
        return self

    def transform(self, df):
        """The features; with keep_target=False, the target and the same-step columns are removed afterwards,
        so the result can go straight into a model (in a pipeline, y is taken from the data before this step)."""
        if not getattr(self, "is_time_series_", True):
            return super().transform(df)
        out = self._transform_features(df)
        if not self.keep_target:
            out = out.drop(columns=[self.target_col_, *self.forbidden_cols_], errors="ignore")
        return out

    _ROW_ID = "__ts_row_id__"

    def _run_aligned(self, frame):
        """Run the accepted code and give the rows back in the order they came in, even if the code sorted
        them and did not sort back (second guard; the checker also rejects such code)."""
        index = frame.index
        tagged = frame.reset_index(drop=True)
        tagged[self._ROW_ID] = np.arange(len(tagged))
        out = super().transform(tagged)
        if self._ROW_ID in out.columns:
            out = out.sort_values(self._ROW_ID, kind="stable").drop(columns=self._ROW_ID)
            out.index = index
        return out

    def _transform_features(self, df):
        """Run the accepted code. If df continues after the fit data (e.g. a separate test file), the last
        HISTORY_STEPS time steps from fit are put in front first, so lag1, mean7, ... are not empty at the
        start; they are removed again afterwards. Rows come back in df's order with df's index."""
        if getattr(self, "time_col_", None) in df.columns:
            df = self._with_real_times(df)
        history = getattr(self, "history_", None)
        if history is None or len(df) == 0 or self.time_col_ not in df.columns:
            return self._run_aligned(df)
        keys = self._keys()
        earlier = history[history[self.time_col_] < df[self.time_col_].min()]
        if self.group_col_:
            earlier = earlier[earlier[self.group_col_].isin(df[self.group_col_].unique())]
        if earlier.empty:
            return self._run_aligned(df)
        earlier = earlier[[c for c in df.columns if c in earlier.columns]]
        combined = pd.concat([earlier, df], ignore_index=True)
        out = self._run_aligned(combined)
        out = out.iloc[len(earlier):]
        out.index = df.index
        logger.info(f"TS_FEATURES transform: used {len(earlier)} earlier rows from fit as history")
        return out


class SemGenTsFeatures:  # pylint: disable=too-few-public-methods
    def generate_features_estimator(self, nl_prompt, name, how_many, time_col, target_col, group_col, forbidden_cols,
                                    keep_target=True, horizon=1, known_ahead_cols="auto", improve_rounds=1):
        return LLMTimeSeriesFeatureGenerator(
            nl_prompt, how_many, time_col, target_col, group_col,
            forbidden_cols if isinstance(forbidden_cols, str) else tuple(forbidden_cols),
            keep_target=keep_target,
            horizon=horizon,
            known_ahead_cols=known_ahead_cols if isinstance(known_ahead_cols, str) else tuple(known_ahead_cols or ()),
            improve_rounds=improve_rounds,
            _pipeline_summary=skrub.var(f"sempipes_pipeline_summary__{name}", None),
            _prefitted_state=skrub.var(f"sempipes_prefitted_state__{name}", None),
            _memory=skrub.var(f"sempipes_memory__{name}", []),
            _inspirations=skrub.var(f"sempipes_inspirations__{name}", []),
        )


def sem_gen_ts_features(
    self: DataOp,
    nl_prompt: str,
    name: str,
    time_col: str = "auto",
    target_col: str = "auto",
    group_col: str | None = "auto",
    forbidden_cols: tuple | str = "auto",
    how_many: int = 10,
    keep_target: bool = True,
    horizon: int = 1,
    known_ahead_cols: tuple | str = "auto",
    improve_rounds: int = 1,
) -> DataOp:
    """known_ahead_cols: columns whose FUTURE values are known when we forecast (e.g. Open, Promo, StateHoliday
    in Rossmann: they are in the test file). The LLM may use their later values ("closed tomorrow").
    "auto" = found by the LLM (only flags / categories are accepted); () = none.
    improve_rounds: after the first accepted code, how often the LLM gets a quality report and may improve it."""
    estimator = SemGenTsFeatures().generate_features_estimator(
        nl_prompt, name, how_many, time_col, target_col, group_col, forbidden_cols, keep_target, horizon,
        known_ahead_cols, improve_rounds)
    return self.skb.apply(estimator, how="no_wrap").skb.set_name(name)
