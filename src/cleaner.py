"""Modular data cleaning pipeline with a human-readable audit log."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from src.profiler import (
    column_kind,
    iqr_bounds,
    is_date_text,
    is_numeric_text,
    parse_dates,
    parse_numeric_strings,
)

Log = list[str]
_NULL_TOKENS = {"", "nan", "none", "null", "n/a", "na", "-"}


@dataclass
class CleaningConfig:
    """User-selectable cleaning options."""

    fix_numeric: bool = True
    parse_dates: bool = True
    clean_text: bool = True
    text_case: str = "title"  # title | lower | none
    remove_duplicates: bool = True
    handle_missing: bool = True
    numeric_strategy: str = "median"  # median | mean | zero | drop
    categorical_strategy: str = "mode"  # mode | unknown | drop
    handle_outliers: bool = True
    outlier_method: str = "cap"  # cap | remove


def _text_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if column_kind(df[c]) == "categorical" and not ptypes.is_datetime64_any_dtype(df[c])]


# ----------------------------------------------------------- individual steps
def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, Log]:
    """Drop exact duplicate rows."""
    n = int(df.duplicated().sum())
    if n == 0:
        return df, ["No duplicate rows found"]
    return df.drop_duplicates().reset_index(drop=True), [f"Removed {n} duplicate rows"]


def clean_text_columns(df: pd.DataFrame, case: str = "title") -> tuple[pd.DataFrame, Log]:
    """Strip whitespace, null-ify blank tokens and standardise casing on low-cardinality text."""
    df, log = df.copy(), []
    for col in _text_cols(df):
        s = df[col]
        non_null = s.dropna()
        if non_null.empty:
            continue
        str_s = s.where(s.isna(), s.astype(str))
        stripped = str_s.str.strip()
        stripped = stripped.where(~stripped.str.lower().isin(_NULL_TOKENS), np.nan)
        changed = int(((stripped != str_s) & ~(stripped.isna() & str_s.isna())).sum())
        result = stripped
        case_applied = False
        uniq_ratio = stripped.nunique() / max(stripped.notna().sum(), 1)
        if case in ("title", "lower") and (uniq_ratio < 0.5 or stripped.nunique() <= 50):
            result = result.str.title() if case == "title" else result.str.lower()
            case_applied = True
        df[col] = result
        if changed or case_applied:
            extra = f" and standardised to {case} case" if case_applied else ""
            trimmed = f" ({changed} values fixed)" if changed else ""
            log.append(f"Cleaned text in '{col}': trimmed whitespace{extra}{trimmed}")
    return df, log or ["No text columns needed cleaning"]


def fix_numeric_strings(df: pd.DataFrame) -> tuple[pd.DataFrame, Log]:
    """Convert text columns holding numbers with symbols to float."""
    df, log = df.copy(), []
    for col in _text_cols(df):
        if is_numeric_text(df[col]):
            before_na = int(df[col].isna().sum())
            df[col] = parse_numeric_strings(df[col])
            lost = int(df[col].isna().sum()) - before_na
            note = f" ({lost} unparseable values set to missing)" if lost > 0 else ""
            log.append(f"Converted '{col}' from text to numeric{note}")
    return df, log or ["No numeric-as-text columns found"]


def parse_date_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, Log]:
    """Convert date-like text columns to datetime64."""
    df, log = df.copy(), []
    for col in _text_cols(df):
        if is_date_text(df[col]):
            df[col] = parse_dates(df[col])
            log.append(f"Parsed '{col}' to datetime ({int(df[col].isna().sum())} missing/unparseable)")
    return df, log or ["No date-like text columns found"]


def handle_missing_values(
    df: pd.DataFrame, numeric_strategy: str = "median", categorical_strategy: str = "mode"
) -> tuple[pd.DataFrame, Log]:
    """Impute or drop missing values by column type."""
    df, log = df.copy(), []
    drop_cols: list[str] = []
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        if n_miss == 0:
            continue
        if n_miss == len(df):
            log.append(f"Skipped '{col}': 100% missing")
            continue
        kind = column_kind(df[col])
        if kind == "numeric":
            if numeric_strategy == "drop":
                drop_cols.append(col)
                continue
            value = {"median": df[col].median(), "mean": df[col].mean(), "zero": 0.0}[numeric_strategy]
            df[col] = df[col].fillna(value)
            log.append(f"Filled {n_miss} missing in '{col}' with {numeric_strategy}")
        elif kind == "categorical" and not ptypes.is_datetime64_any_dtype(df[col]):
            if categorical_strategy == "drop":
                drop_cols.append(col)
                continue
            mode = df[col].mode(dropna=True)
            value = mode.iloc[0] if categorical_strategy == "mode" and len(mode) else "Unknown"
            label = "mode" if categorical_strategy == "mode" and len(mode) else "'Unknown'"
            df[col] = df[col].fillna(value)
            log.append(f"Filled {n_miss} missing in '{col}' with {label}")
    if drop_cols:
        before = len(df)
        df = df.dropna(subset=drop_cols).reset_index(drop=True)
        log.append(f"Dropped {before - len(df)} rows with missing values in {', '.join(drop_cols)}")
    return df, log or ["No missing values to handle"]


def handle_outliers(df: pd.DataFrame, method: str = "cap") -> tuple[pd.DataFrame, Log]:
    """Cap (winsorize) or remove IQR outliers in numeric columns."""
    df, log = df.copy(), []
    num_cols = [c for c in df.columns if column_kind(df[c]) == "numeric"]
    keep = pd.Series(True, index=df.index)
    for col in num_cols:
        bounds = iqr_bounds(df[col])
        if bounds is None:
            continue
        lo, hi = bounds
        mask = (df[col] < lo) | (df[col] > hi)
        n = int(mask.sum())
        if n == 0:
            continue
        if method == "remove":
            keep &= ~mask
            log.append(f"Flagged {n} outlier rows in '{col}' for removal")
        else:
            df[col] = df[col].clip(lo, hi)
            log.append(f"Capped {n} outliers in '{col}' to [{lo:.2f}, {hi:.2f}]")
    if method == "remove" and (~keep).any():
        removed = int((~keep).sum())
        df = df[keep].reset_index(drop=True)
        log.append(f"Removed {removed} rows containing outliers")
    return df, log or ["No outliers detected"]


# ----------------------------------------------------------------- pipeline
def run_pipeline(df: pd.DataFrame, config: CleaningConfig | None = None) -> tuple[pd.DataFrame, Log]:
    """Apply the selected cleaning steps in a safe order and return (df, audit log)."""
    cfg = config or CleaningConfig()
    out, log = df.copy(), []

    def step(func, *args):
        nonlocal out
        out, entries = func(out, *args)
        log.extend(entries)

    if cfg.fix_numeric:
        step(fix_numeric_strings)
    if cfg.parse_dates:
        step(parse_date_columns)
    if cfg.clean_text:
        step(clean_text_columns, cfg.text_case)
    if cfg.remove_duplicates:
        step(remove_duplicates)
    if cfg.handle_missing:
        step(handle_missing_values, cfg.numeric_strategy, cfg.categorical_strategy)
    if cfg.handle_outliers:
        step(handle_outliers, cfg.outlier_method)
    return out, log


def auto_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, Log]:
    """One-click safe cleaning with recommended defaults."""
    return run_pipeline(df, CleaningConfig())


def config_to_dict(cfg: CleaningConfig) -> dict:
    """Serialise a config for display/export."""
    return asdict(cfg)
