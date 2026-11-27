"""Automated EDA: column classification, Plotly charts and plain-English insights."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pandas.api import types as ptypes

PRIMARY = "#4F46E5"
_LAYOUT = dict(template="plotly_white", font=dict(family="Inter, sans-serif"), margin=dict(l=20, r=20, t=50, b=20))


def classify_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Split columns into numeric, categorical and datetime lists."""
    out: dict[str, list[str]] = {"numeric": [], "categorical": [], "datetime": []}
    for col in df.columns:
        s = df[col]
        if ptypes.is_datetime64_any_dtype(s):
            out["datetime"].append(col)
        elif ptypes.is_bool_dtype(s):
            out["categorical"].append(col)
        elif ptypes.is_numeric_dtype(s):
            out["numeric"].append(col)
        else:
            out["categorical"].append(col)
    return out


def chartable_categoricals(df: pd.DataFrame, max_unique_ratio: float = 0.9) -> list[str]:
    """Categorical columns that are not ID-like (near-unique) or fully empty."""
    cols = []
    for c in classify_columns(df)["categorical"]:
        s = df[c].dropna()
        if len(s) and (s.nunique() / len(s) <= max_unique_ratio or len(s) < 5):
            cols.append(c)
    return cols


def histogram_with_box(df: pd.DataFrame, col: str) -> go.Figure | None:
    """Histogram with marginal boxplot for a numeric column."""
    s = df[col].dropna()
    if s.empty:
        return None
    fig = px.histogram(df, x=col, nbins=30, marginal="box", color_discrete_sequence=[PRIMARY])
    fig.update_layout(title=f"Distribution of {col}", bargap=0.05, **_LAYOUT)
    return fig


def category_bar(df: pd.DataFrame, col: str, top_n: int = 10) -> go.Figure | None:
    """Horizontal bar of top-N categories with counts and percentages."""
    s = df[col].dropna().astype(str)
    if s.empty:
        return None
    counts = s.value_counts().head(top_n).iloc[::-1]
    pct = counts / len(s) * 100
    fig = go.Figure(
        go.Bar(
            x=counts.values,
            y=counts.index,
            orientation="h",
            marker_color=PRIMARY,
            text=[f"{c:,} ({p:.1f}%)" for c, p in zip(counts.values, pct.values)],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(title=f"Top categories in {col}", xaxis_title="Count", **_LAYOUT)
    return fig


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame | None:
    """Pearson correlation of numeric columns with variance, or None if < 2 columns."""
    num = df[classify_columns(df)["numeric"]].dropna(axis=1, how="all")
    num = num.loc[:, num.nunique() > 1]
    if num.shape[1] < 2 or len(num) < 3:
        return None
    return num.corr()


def correlation_heatmap(df: pd.DataFrame) -> go.Figure | None:
    """Interactive correlation heatmap (needs >= 2 numeric columns)."""
    corr = correlation_matrix(df)
    if corr is None:
        return None
    fig = px.imshow(corr.round(2), text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto")
    fig.update_layout(title="Correlation Heatmap", **_LAYOUT)
    return fig


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for numeric columns (empty frame if none)."""
    nums = classify_columns(df)["numeric"]
    if not nums:
        return pd.DataFrame()
    return df[nums].describe().T.round(2).reset_index().rename(columns={"index": "column"})


def generate_insights(df: pd.DataFrame, max_items: int = 5) -> list[str]:
    """Produce 3-5 plain-English takeaways from the data."""
    insights: list[str] = []
    if df.empty:
        return ["The dataset is empty — nothing to analyse yet."]
    kinds = classify_columns(df)
    insights.append(f"The dataset has {len(df):,} rows and {df.shape[1]} columns "
                    f"({len(kinds['numeric'])} numeric, {len(kinds['categorical'])} categorical, "
                    f"{len(kinds['datetime'])} date).")

    corr = correlation_matrix(df)
    if corr is not None:
        pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
        if not pairs.empty:
            top, bot = pairs.idxmax(), pairs.idxmin()
            insights.append(f"Strongest positive correlation: '{top[0]}' and '{top[1]}' (r = {pairs[top]:.2f}).")
            if pairs[bot] < 0:
                insights.append(f"Strongest negative correlation: '{bot[0]}' and '{bot[1]}' (r = {pairs[bot]:.2f}).")

    skews = {c: df[c].skew() for c in kinds["numeric"] if df[c].nunique() > 2 and df[c].notna().sum() > 3}
    skews = {c: v for c, v in skews.items() if pd.notna(v)}
    if skews:
        c = max(skews, key=lambda k: abs(skews[k]))
        direction = "right (long tail of high values)" if skews[c] > 0 else "left (long tail of low values)"
        insights.append(f"'{c}' is the most skewed numeric column (skew {skews[c]:.2f}), leaning {direction}.")

    for c in chartable_categoricals(df)[:2]:
        vc = df[c].dropna().astype(str).value_counts(normalize=True)
        if not vc.empty:
            insights.append(f"In '{c}', '{vc.index[0]}' dominates with {vc.iloc[0] * 100:.1f}% of records.")

    if kinds["datetime"]:
        d = df[kinds["datetime"][0]].dropna()
        if not d.empty:
            insights.append(f"'{kinds['datetime'][0]}' spans {d.min():%Y-%m-%d} to {d.max():%Y-%m-%d} ({(d.max() - d.min()).days} days).")
    return insights[:max_items]
