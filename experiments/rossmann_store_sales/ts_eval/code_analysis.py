"""Classify LLM-generated `_sem_gen_features` code: what it uses, and whether it depends on row order.

Static flags read the code with comments removed. They are heuristics: they say which pandas
operations appear, not whether those operations are correct.
"""

import ast
import re

import numpy as np
import pandas as pd

from experiments.rossmann_store_sales.ts_eval.data import reorder
from sempipes.code_generation.safe_exec import safe_exec

KEY = ["Store", "Date"]  # one row per store and day

# Operations whose result for a row depends on other rows.
_WINDOW = r"\.(shift|rolling|diff|expanding|ewm|pct_change|cumsum|cumcount|cumprod|cummax|cummin|ffill|bfill)\("
# .map(dict) is a per-row lookup, so it is not listed here.
_CROSS_ROW = _WINDOW + r"|\.(groupby|transform|rank|merge)\(|\.sort_values\("


def _code_without_comments(code: str) -> str:
    try:
        return ast.unparse(ast.parse(code))
    except SyntaxError:
        return code


def static_flags(code: str) -> dict:
    src = _code_without_comments(code)
    groups_by_store = bool(re.search(r"groupby\(\s*\[?\s*['\"]Store['\"]", src))
    return {
        # Reads the Date column at all.
        "uses_date": bool(re.search(r"['\"]Date['\"]", src)),
        # Calendar parts such as month or week of year: fine for forecasting, known in advance.
        "uses_calendar": bool(re.search(r"\.dt\.|\.month\b|\.year\b|isocalendar|weekofyear|dayofyear", src)),
        # Any operation that looks at other rows.
        "uses_cross_row": bool(re.search(_CROSS_ROW, src)),
        # Lags and rolling windows: the typical time-series features.
        "uses_window": bool(re.search(_WINDOW, src)),
        # A window or aggregate computed within each store, i.e. a store's own history.
        "uses_store_history": groups_by_store and bool(re.search(_WINDOW + r"|\.transform\(|\.agg\(", src)),
        "uses_sort_by_date": bool(re.search(r"sort_values\([^)]*Date", src)),
        # Columns not available at prediction time.
        "uses_customers": "Customers" in src,
        "uses_sales": bool(re.search(r"['\"]Sales['\"]", src)),
    }


def _new_columns(func, X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = func(X.copy(deep=True))
    return out, [c for c in out.columns if c not in X.columns]


def _same_values(a: pd.Series, b: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        return bool(np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True, rtol=1e-6, atol=1e-9))
    return bool((a.astype(str) == b.astype(str)).all())


def runtime_checks(code: str, X: pd.DataFrame) -> dict:
    """Run the code on the full training data in two row orders and compare outputs row by row."""
    result = {"runs_on_full_data": False, "error": None, "n_new_features": 0, "new_features": "",
              "order_dependent_features": "", "reorders_rows": False}
    try:
        func = safe_exec(code, variable_to_return="_sem_gen_features")
        out_a, new_cols = _new_columns(func, reorder(X, "by_store"))
        X_shuffled = reorder(X, "shuffled", seed=1)
        out_b, _ = _new_columns(func, X_shuffled)
    except Exception as e:  # pylint: disable=broad-except
        result["error"] = f"{type(e).__name__}: {e}"[:300]
        return result

    result["runs_on_full_data"] = True
    result["n_new_features"] = len(new_cols)
    result["new_features"] = ";".join(new_cols)

    if len(out_a) != len(X) or len(out_b) != len(X):
        result["error"] = "row count changed"
        return result

    # In a pipeline, y stays in the input order. Code that returns rows in another order
    # silently pairs every feature row with the wrong target. SemPipes only checks the row count.
    result["reorders_rows"] = not out_b[KEY].reset_index(drop=True).equals(X_shuffled[KEY].reset_index(drop=True))

    a = out_a.set_index(KEY).sort_index()
    b = out_b.set_index(KEY).sort_index()
    dependent = [c for c in new_cols if c in b.columns and not _same_values(a[c], b[c])]
    result["order_dependent_features"] = ";".join(dependent)
    return result


def analyse_code(code: str, X: pd.DataFrame) -> dict:
    checks = runtime_checks(code, X)
    return {**static_flags(code), **checks, "uses_order_dependent": bool(checks["order_dependent_features"])}
