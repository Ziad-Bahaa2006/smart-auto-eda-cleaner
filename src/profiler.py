"""Data health diagnostics and quality scoring."""
from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

_CURRENCY_RE = re.compile(r"(?i)egp|usd|sar|aed|eur|gbp|le\b|\$|€|£|ج\.م|%|,|\s")
HIGH_MISSING_THRESHOLD = 0.20


# ----------------------------------------------------------------- helpers
def parse_numeric_strings(series: pd.Series) -> pd.Series:
    """Convert strings such as '$1,250.50', ' 450 ', '12%' or '300 EGP' to floats."""
    cleaned = series.astype("string").str.replace(_CURRENCY_RE, "", regex=True)
    cleaned = cleaned.str.replace("\u066b", ".", regex=False)  # Arabic decimal separator
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def is_numeric_text(series: pd.Series, threshold: float = 0.8) -> bool:
    """True if an object/string column mostly holds numbers formatted as text."""
    if not (ptypes.is_object_dtype(series) or ptypes.is_string_dtype(series)):
        return False
    non_null = series.dropna()
    non_null = non_null[non_null.astype(str).str.strip() != ""]
    if len(non_null) == 0:
        return False
    parsed = parse_numeric_strings(non_null)
    return bool(parsed.notna().mean() >= threshold)


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse mixed-format date strings (day-first aware) into datetime64."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, format="mixed", dayfirst=True, errors="coerce")


def is_date_text(series: pd.Series, threshold: float = 0.8) -> bool:
    """True if an object/string column mostly holds date-like strings."""
    if not (ptypes.is_object_dtype(series) or ptypes.is_string_dtype(series)):
        return False
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if len(non_null) == 0:
        return False
    has_sep = non_null.str.contains(r"[-/.]|\s[A-Za-z]{3}", regex=True)
    if has_sep.mean() < threshold:
        return False
    if is_numeric_text(non_null.to_frame("v")["v"], 0.95) and not non_null.str.contains(r"[-/]").mean() > 0.9:
        return False
    return bool(parse_dates(non_null).notna().mean() >= threshold)


def iqr_bounds(series: pd.Series) -> tuple[float, float] | None:
    """Return (lower, upper) IQR fences, or None if not computable."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 5:
        return None
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return None
    lower = float(q1 - 1.5 * iqr)
    if (s >= 0).mean() >= 0.9:  # predominantly non-negative metric: negatives are anomalies
        lower = max(lower, 0.0)
    return lower, float(q3 + 1.5 * iqr)


def count_outliers(series: pd.Series) -> int:
    """Count values outside the IQR fences."""
    s = pd.to_numeric(series, errors="coerce")
    bounds = iqr_bounds(s)
    if bounds is None:
        return 0
    return int(((s < bounds[0]) | (s > bounds[1])).sum())


def has_text_inconsistency(series: pd.Series) -> bool:
    """Detect whitespace or casing variants of the same category."""
    if not (ptypes.is_object_dtype(series) or ptypes.is_string_dtype(series)):
        return False
    s = series.dropna().astype(str)
    if s.empty:
        return False
    if (s != s.str.strip()).any():
        return True
    return s.nunique() != s.str.strip().str.lower().nunique()


def column_kind(series: pd.Series) -> str:
    """Return inferred semantic type: numeric, datetime, boolean, categorical."""
    if ptypes.is_bool_dtype(series):
        return "boolean"
    if ptypes.is_numeric_dtype(series):
        return "numeric"
    if ptypes.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"


# ---------------------------------------------------------------- profiling
def _column_diagnostics(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int, int]:
    """Build the column table; also return (malformed_cols, outlier_cells, numeric_cells)."""
    rows: list[dict[str, Any]] = []
    malformed_cols = outlier_cells = numeric_cells = 0
    n = len(df)
    for col in df.columns:
        s = df[col]
        issues: list[str] = []
        kind = column_kind(s)
        numeric_for_outliers: pd.Series | None = None
        miss = int(s.isna().sum())
        miss_pct = miss / n if n else 0.0

        if kind == "categorical":
            if is_numeric_text(s):
                issues.append("Numeric stored as text")
                kind = "numeric (as text)"
                numeric_for_outliers = parse_numeric_strings(s)
                malformed_cols += 1
            elif is_date_text(s):
                issues.append("Date stored as text")
                kind = "datetime (as text)"
                malformed_cols += 1
            elif has_text_inconsistency(s):
                issues.append("Whitespace/casing inconsistency")
        elif kind == "numeric":
            numeric_for_outliers = s

        if numeric_for_outliers is not None:
            numeric_cells += int(numeric_for_outliers.notna().sum())
            n_out = count_outliers(numeric_for_outliers)
            if n_out:
                issues.append("Contains outliers (IQR)")
                outlier_cells += n_out

        if n and miss == n:
            issues.append("100% missing")
        elif miss_pct > HIGH_MISSING_THRESHOLD:
            issues.append("High missingness (>20%)")
        if n > 1 and s.nunique(dropna=True) == 1 and miss < n:
            issues.append("Constant column")

        rows.append(
            {
                "Column": str(col),
                "Inferred Dtype": kind,
                "Pandas Dtype": str(s.dtype),
                "Missing": miss,
                "Missing %": round(miss_pct * 100, 2),
                "Unique": int(s.nunique(dropna=True)),
                "Issues": "; ".join(issues) if issues else "OK",
            }
        )
    table = pd.DataFrame(
        rows,
        columns=["Column", "Inferred Dtype", "Pandas Dtype", "Missing", "Missing %", "Unique", "Issues"],
    )
    return table, malformed_cols, outlier_cells, numeric_cells


def compute_health_score(
    missing_frac: float, dup_frac: float, malformed_col_frac: float, outlier_frac: float
) -> tuple[float, dict[str, float]]:
    """Weighted penalty formula -> (score 0-100, penalty breakdown).

    Weights: missing 30, duplicates 20, malformed numeric/date text 25, outliers 25.
    """
    penalties = {
        "Missing values": min(missing_frac / 0.25, 1.0) * 30,
        "Duplicate rows": min(dup_frac / 0.10, 1.0) * 20,
        "Malformed columns": min(malformed_col_frac / 0.30, 1.0) * 25,
        "Outliers": min(outlier_frac / 0.05, 1.0) * 25,
    }
    score = max(0.0, 100.0 - sum(penalties.values()))
    return round(score, 1), {k: round(v, 2) for k, v in penalties.items()}


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Compute KPIs, health score and the column-level diagnostic table."""
    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols
    missing = int(df.isna().sum().sum())
    dups = int(df.duplicated().sum()) if n_rows else 0
    table, malformed, out_cells, num_cells = _column_diagnostics(df)

    missing_frac = missing / total_cells if total_cells else 0.0
    dup_frac = dups / n_rows if n_rows else 0.0
    malformed_frac = malformed / n_cols if n_cols else 0.0
    outlier_frac = out_cells / num_cells if num_cells else 0.0
    score, penalties = compute_health_score(missing_frac, dup_frac, malformed_frac, outlier_frac)
    if total_cells == 0:
        score, penalties = 0.0, {}

    return {
        "rows": n_rows,
        "columns": n_cols,
        "missing_cells": missing,
        "missing_pct": round(missing_frac * 100, 2),
        "duplicate_rows": dups,
        "duplicate_pct": round(dup_frac * 100, 2),
        "outlier_cells": out_cells,
        "malformed_columns": malformed,
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1024**2, 3),
        "health_score": score,
        "penalties": penalties,
        "column_table": table,
    }
