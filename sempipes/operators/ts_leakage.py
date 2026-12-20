"""Leakage checks for LLM-generated time-series feature code (version 2).

The idea: we do not READ the generated code, we TEST it. We run the generated function
several times on slightly changed data and look for features that change when they should not.

  A) row order       - the rows must come back in the original order with the original index
  D) series mixing   - each series (e.g. each store) alone must give the same features
  C) same day        - changing the target (and forbidden same-day columns like Customers)
                       on one day must not change that day's features
  B) future          - removing (or, for known-in-advance columns, changing) the rows after a cutoff must not
                       change earlier features; cutoffs at 70% and right before missing values (bfill)

Version 2 runs ALL checks and reports ALL problems at once, so the LLM can fix everything in one retry.
"""

import re

import numpy as np
import pandas as pd


class TimeSeriesLeakageError(AssertionError):
    """Raised when generated feature code uses information it must not use."""

    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report or {}


def _same(a, b):
    a = pd.to_numeric(pd.Series(a), errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(pd.Series(b), errors="coerce").to_numpy(dtype=float)
    return np.allclose(a, b, equal_nan=True, rtol=1e-6, atol=1e-9)


def _keyed(df, keys):
    return df.set_index(keys).sort_index()


def _changed(new_cols, ref, other, rows):
    """Columns whose values on `rows` differ between the reference output and another run."""
    bad = []
    for c in new_cols:
        if c not in other.columns:
            continue
        if not _same(ref.loc[rows, c], other.loc[rows, c]):
            bad.append(c)
    return bad


def find_leaks(func, df, time_col, target_col, group_col=None, forbidden_cols=(), cutoff_quantile=0.7,
               horizon=1, known_ahead_cols=()):
    """Run all checks. Returns (new_cols, report).

    report is a dict:  {"order": True/False, "mix": [...], "same_day": [...], "future": [...], "crash": "..."}
    The lists contain the names of the leaking feature columns.
    """
    keys = [group_col, time_col] if group_col else [time_col]
    original = df.reset_index(drop=True)
    out = func(original.copy())
    new_cols = [c for c in out.columns if c not in original.columns]
    report = {"order": False, "mix": [], "same_day": [], "future": [], "crash": None}

    # A) row order
    same_rows = out.index.equals(original.index) and out[keys].reset_index(drop=True).equals(
        original[keys].reset_index(drop=True))
    report["order"] = not same_rows
    ref = _keyed(out, keys)

    crashes = []

    def attempt(check_name, fn):
        """Run one check. If the generated code crashes here, note it and go on with the other checks,
        so that one crash does not hide leaks that the other checks would find."""
        try:
            fn()
        except Exception as e:  # pylint: disable=broad-except
            crashes.append(f"{check_name}: {type(e).__name__}: {e}")

    # A2) row order on SHUFFLED input: code that sorts and never sorts back looks fine on a table that is
    # already sorted (like most training tables), but scrambles the rows of an unsorted one (e.g. history
    # rows in front of test rows) -> predictions land on the wrong rows. So: shuffle, run, compare.
    def check_order_shuffled():
        shuffled = original.sample(frac=1.0, random_state=0).reset_index(drop=True)
        o = func(shuffled.copy())
        if not (o.index.equals(shuffled.index) and o[keys].reset_index(drop=True).equals(shuffled[keys])):
            report["order"] = True

    attempt("row order (shuffled input)", check_order_shuffled)

    # D) series mixing: each series alone must give the same features
    def check_mix():
        mixed = set()
        for g in original[group_col].unique():
            part = _keyed(func(original[original[group_col] == g].copy()), keys)
            mixed.update(_changed(new_cols, ref, part, part.index))
        report["mix"] = sorted(mixed)

    if group_col:
        attempt("series check (one series alone)", check_mix)

    # C) same day / horizon: change the target and the forbidden columns on one day d; the features of
    #    day d must not change, and with a forecast horizon h also those of the next h-1 time steps (they are
    #    forecast at the same moment, before d is known). Several days are tested (first, second, middle, last),
    #    because some leaks only show at the edges (e.g. bfill fills the first day with values from later days).
    dates = np.sort(original[time_col].unique())
    test_days = list(dict.fromkeys([dates[0], dates[min(1, len(dates) - 1)], dates[len(dates) // 2], dates[-1]]))
    same_day = set()
    for day in test_days:
        def check_day(day=day):
            pert = original.copy()
            mask = pert[time_col] == day
            for col in [target_col, *forbidden_cols]:
                pert.loc[mask, col] = pert.loc[mask, col] * 10 + 1
            out_pert = _keyed(func(pert), keys)
            i = int(np.searchsorted(dates, day))
            blocked = dates[i:i + max(1, int(horizon))]          # day d and the next h-1 time steps
            when = ref.index.get_level_values(time_col) if group_col else ref.index
            same_day.update(_changed(new_cols, ref, out_pert, ref.index[np.isin(when, blocked)]))
        attempt("same-day check", check_day)
    report["same_day"] = sorted(same_day)

    # B) future: the rows after a cutoff date must not influence the features up to the cutoff.
    #    Cutoffs: one at 70% of the time range, plus up to 3 dates right before MISSING values (gaps), because
    #    bfill / interpolate only leak where a value is missing (they copy the next known value backwards).
    times = np.sort(original[time_col].unique())  # works for dates and for sortable text like "2011-01-01"
    cutoffs = [times[min(int(len(times) * cutoff_quantile), len(times) - 1)]]
    value_cols = [c for c in original.columns if c not in (time_col, group_col, *known_ahead_cols)]
    gap_days = np.sort(original.loc[original[value_cols].isna().any(axis=1), time_col].unique())
    gap_days = [t for t in gap_days if t != times[-1]]
    if gap_days:
        picks = np.linspace(0, len(gap_days) - 1, min(3, len(gap_days))).round().astype(int)
        cutoffs += [gap_days[i] for i in dict.fromkeys(picks)]
    cutoffs = list(dict.fromkeys(cutoffs))

    # Columns KNOWN IN ADVANCE (e.g. Open, Promo, holidays: they are in the test file too) may be used at
    # later dates ("closed tomorrow"). Then the later rows are kept and only the UNKNOWN columns of the later
    # rows are changed; without known-ahead columns the later rows are simply removed.
    per_series = original.groupby(group_col) if group_col else None
    unknown = [c for c in value_cols if pd.api.types.is_numeric_dtype(original[c])
               and not (per_series is not None and per_series[c].nunique(dropna=False).max() <= 1)]  # static per series = known

    future_bad = set()
    for cutoff in cutoffs:
        def check_future(cutoff=cutoff):
            if known_ahead_cols:
                pert = original.copy()
                later = pert[time_col] > cutoff
                for c in unknown:
                    pert.loc[later, c] = pert.loc[later, c] * 10 + 1
                other = _keyed(func(pert), keys)
                rows = ref.index[(ref.index.get_level_values(time_col) if group_col else ref.index) <= cutoff]
            else:
                other = _keyed(func(original[original[time_col] <= cutoff].copy()), keys)
                rows = other.index
            future_bad.update(_changed(new_cols, ref, other, rows))
        attempt("future check (later dates removed or changed)", check_future)
    report["future"] = sorted(future_bad)

    report["crash"] = " | ".join(dict.fromkeys(crashes)) or None
    return new_cols, report


def leaking_columns(report):
    return sorted(set(report["mix"]) | set(report["same_day"]) | set(report["future"]))


def has_problem(report):
    return report["order"] or bool(leaking_columns(report)) or report["crash"] is not None


def explain(report, time_col, target_col, group_col=None, forbidden_cols=(), horizon=1, known_ahead_cols=()):
    """One message with ALL problems and how to fix each one (this text is sent back to the LLM)."""
    msgs = []
    if report["order"]:
        msgs.append("ROW ORDER: the function changed the row order or the index (e.g. sort_values(...)"
                    ".reset_index(drop=True)). Sort a copy if needed, but return the rows in the ORIGINAL order "
                    "with the ORIGINAL index, e.g. `df = df.sort_values([...]); ...; return df.sort_index()` "
                    "without reset_index.")
    if report["mix"]:
        msgs.append(f"SERIES MIXING in {report['mix']}: values of different '{group_col}' series are mixed. "
                    f"Compute every lag/rolling statistic within its series: "
                    f"df.groupby('{group_col}')['{target_col}'].shift(1).")
    if report["same_day"]:
        cols = ", ".join([f"'{target_col}'", *[f"'{c}'" for c in forbidden_cols]])
        h = max(1, int(horizon))
        if h == 1:
            msgs.append(f"SAME-DAY LEAKAGE in {report['same_day']}: these features use today's value of {cols}, "
                        f"which is not known when we predict today. Only use values from earlier days: shift(1) "
                        f"BEFORE rolling/ewm/expanding (e.g. s.shift(1).rolling(7).mean()), no ratios or "
                        f"differences with today's value.")
        else:
            msgs.append(f"HORIZON LEAKAGE in {report['same_day']}: the forecast horizon is {h} steps, so for time "
                        f"t the newest known value of {cols} is the one at t-{h}. These features use newer values. "
                        f"Use shift({h}) or more (e.g. s.shift({h}).rolling(7).mean(), lags {h}, {h + 1}, "
                        f"{max(h + 1, 2 * h)}); shift(1)...shift({h - 1}) are not allowed.")
    if report["future"]:
        msgs.append(f"FUTURE LEAKAGE in {report['future']}: these features use later dates. Do not use "
                    f"shift(-k), center=True, bfill, or mean/std/min/max over the whole column or whole series "
                    f"(use expanding() on shifted values instead)."
                    + (f" Future values are ONLY allowed for the columns known in advance: {list(known_ahead_cols)}."
                       if known_ahead_cols else ""))
    if report["crash"]:
        msgs.append(f"CRASH: the code failed on a subset of the data (one series alone, or fewer dates): "
                    f"{report['crash']}. The code must work for any number of rows and series.")
    return "The generated features break time-series rules:\n- " + "\n- ".join(msgs)


def code_hints(code, time_col, target_col, group_col=None, horizon=1, known_ahead_cols=()):
    """Point at the line patterns that usually CAUSE the problems found by the tests.
    The tests decide whether code is rejected; these hints only tell the LLM where to look."""
    hints = []
    if re.search(r"bfill|backfill", code):
        hints.append("You use bfill / fillna(method='bfill'). It copies LATER values backwards and, on the whole "
                     "table, copies values from OTHER series. Remove it: leave NaN (the model handles NaN) or use "
                     "fillna(0).")
    if re.search(r"ffill|method=['\"]pad", code) and group_col:
        hints.append(f"You use ffill on the whole table; this copies values from one '{group_col}' into the next. "
                     f"Remove it, or do it within each series: df.groupby('{group_col}')[col].ffill().")
    h = max(1, int(horizon))
    short = sorted({int(k) for k in re.findall(r"\.shift\(\s*(?:periods\s*=\s*)?(\d+)\s*\)", code) if 0 < int(k) < h})
    if short:
        hints.append(f"You use shift({', '.join(map(str, short))}), but the forecast horizon is {h}: values newer "
                     f"than t-{h} are not known yet. Use shift({h}) or larger.")
    if re.search(r"\.shift\(\s*-", code):
        hints.append("You use shift(-k): that is a FUTURE value. Only use shift(k) with k >= 1"
                     + (f" (shift(-k) is allowed ONLY on the known-in-advance columns {list(known_ahead_cols)})."
                        if known_ahead_cols else "."))
    if re.search(r"center\s*=\s*True", code):
        hints.append("You use center=True: the window includes future rows. Remove it.")
    if group_col and re.search(r"\.shift\([^)]*\)\s*\.\s*(rolling|ewm|expanding)\(", code) and \
            not re.search(r"lambda[^:]*:[^\n]*\.shift\([^)]*\)\s*\.\s*(rolling|ewm|expanding)", code):
        hints.append(f"You write df.groupby('{group_col}')[col].shift(1).rolling(...) (or .ewm/.expanding). Only "
                     f"the shift is done per series; the rolling runs over the WHOLE column and crosses from one "
                     f"'{group_col}' into the next. Write: df.groupby('{group_col}')[col].transform(lambda s: "
                     f"s.shift(1).rolling(7, min_periods=1).mean()).")
    if ".shift(" in code and "sort_values" not in code:
        hints.append(f"You never sort. The rows are NOT in time order (newest dates come first, series are "
                     f"interleaved), so shift(1) does not give the previous day. Start with "
                     f"d = df.sort_values(['{group_col}', '{time_col}']) if group_col else df.sort_values('{time_col}'), "
                     f"compute the features on d, and end with return d.sort_index().")
    return hints


def check_ts_leakage(func, df, time_col, target_col, group_col=None, forbidden_cols=(), cutoff_quantile=0.7,
                     horizon=1, known_ahead_cols=()):
    """Raise TimeSeriesLeakageError listing ALL problems; return the new columns if there are none."""
    new_cols, report = find_leaks(func, df, time_col, target_col, group_col, forbidden_cols, cutoff_quantile, horizon,
                                  known_ahead_cols)
    if has_problem(report):
        raise TimeSeriesLeakageError(explain(report, time_col, target_col, group_col, forbidden_cols, horizon,
                                             known_ahead_cols), report)
    return new_cols


# --------------------------------------------------------------------------- automatic same-day columns
def suspect_same_day_columns(df, time_col, target_col, group_col=None, r2_now_min=0.5, r2_gain_min=0.25,
                             rebuild_r2_min=0.999):
    """Find columns that look like they are only known at the END of a time step (like the target).

    Two statistical tests on the given data (use training data only):
      1. "rebuild": the candidate columns of the SAME row rebuild the target (almost) exactly
         (linear regression R^2 >= rebuild_r2_min), and without the column the error clearly grows
         (e.g. casual + registered = cnt).
      2. "today >> yesterday": the column's value today explains the target much better than its value
         yesterday (R^2 today >= r2_now_min and R^2 today - R^2 yesterday >= r2_gain_min). Series levels are
         removed first, so a store being big does not count.
    Both tests run twice: on the values, and on the day-to-day CHANGES. Changes matter for trending series
    (e.g. stock prices): there every price is close to yesterday's price, so the values hide a same-day column,
    but today's change in High, Low or Adj Close still moves with today's change in Close.
    Returns {column: reason}.
    """
    keys = [group_col, time_col] if group_col else [time_col]
    d = df.sort_values(keys).reset_index(drop=True)
    candidates = [c for c in d.columns if c not in (time_col, target_col, group_col)
                  and pd.api.types.is_numeric_dtype(d[c]) and d[c].nunique() > 2]
    if not candidates:
        return {}

    def within(frame, how):  # per series: remove the level, or take the change from the previous step
        if how == "values":
            return frame - frame.groupby(d[group_col]).transform("mean") if group_col else frame
        return frame.groupby(d[group_col]).diff() if group_col else frame.diff()

    def previous(frame):
        return frame.groupby(d[group_col]).shift(1) if group_col else frame.shift(1)

    def r2(a, b):
        ok = a.notna() & b.notna()
        if ok.sum() < 10 or a[ok].std() == 0 or b[ok].std() == 0:
            return 0.0
        return float(np.corrcoef(a[ok], b[ok])[0, 1] ** 2)

    found = {}
    for how in ("values", "changes"):
        y = within(d[target_col].astype(float), how)
        X = within(d[candidates].astype(float), how)
        lag = previous(X)
        label = "" if how == "values" else " (day-to-day changes)"

        # test 2: today much better than yesterday
        for c in candidates:
            now, before = r2(X[c], y), r2(lag[c], y)
            if now >= r2_now_min and now - before >= r2_gain_min:
                found.setdefault(c, f"today's value explains the target much better than yesterday's{label} "
                                    f"(R2 {now:.2f} vs {before:.2f})")

        # test 1: columns of the same row rebuild the target
        ok = X.notna().all(axis=1) & y.notna()
        if ok.sum() >= 10 and y[ok].var() > 0:
            def fit_r2(cols, X=X, y=y, ok=ok):
                A = np.column_stack([X.loc[ok, cols].to_numpy(), np.ones(ok.sum())])
                coef, *_ = np.linalg.lstsq(A, y[ok].to_numpy(), rcond=None)
                res = y[ok].to_numpy() - A @ coef
                return 1 - res.var() / y[ok].var()
            full = fit_r2(candidates)
            if full >= rebuild_r2_min:
                for c in candidates:
                    rest = [k for k in candidates if k != c]
                    without = fit_r2(rest) if rest else 0.0
                    if (1 - without) >= 3 * (1 - full) + 0.002:  # the rest can no longer rebuild the target
                        found.setdefault(c, f"together with other columns of the same row it rebuilds the "
                                            f"target{label} exactly (R2 {full:.3f}; without it {without:.3f})")
    return found
