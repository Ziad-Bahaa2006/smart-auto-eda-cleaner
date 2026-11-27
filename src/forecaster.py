"""Lightweight time-series aggregation and forecasting (Holt-Winters with linear fallback)."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.analyzer import classify_columns

FREQS = {"Daily": ("D", 7), "Weekly": ("W", 52), "Monthly": ("MS", 12)}


@dataclass
class ForecastResult:
    """Container for forecast output."""

    history: pd.Series
    forecast: pd.Series
    lower: pd.Series
    upper: pd.Series
    model: str
    kpis: dict[str, Any] = field(default_factory=dict)


def detect_ts_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (datetime columns with data, numeric columns with data)."""
    kinds = classify_columns(df)
    dates = [c for c in kinds["datetime"] if df[c].notna().sum() >= 2]
    nums = [c for c in kinds["numeric"] if df[c].notna().sum() >= 2]
    return dates, nums


def aggregate_series(df: pd.DataFrame, date_col: str, metric: str, frequency: str = "Monthly", agg: str = "sum") -> pd.Series:
    """Aggregate a metric over time at the given frequency (gaps filled with 0)."""
    freq = FREQS[frequency][0]
    data = df[[date_col, metric]].dropna()
    if data.empty:
        return pd.Series(dtype=float)
    series = data.set_index(date_col)[metric].sort_index().resample(freq).agg(agg).fillna(0.0)
    return series.astype(float)


def _linear(series: pd.Series, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(len(series)).reshape(-1, 1)
    model = LinearRegression().fit(x, series.values)
    fitted = model.predict(x)
    pred = model.predict(np.arange(len(series), len(series) + horizon).reshape(-1, 1))
    return pred, series.values - fitted


def forecast_series(series: pd.Series, horizon: int, frequency: str = "Monthly") -> ForecastResult:
    """Forecast `horizon` periods ahead; raises ValueError if the series is too short."""
    if len(series) < 3:
        raise ValueError("Need at least 3 time periods to forecast. Try a finer aggregation frequency.")
    horizon = int(max(1, horizon))
    freq, seasonal = FREQS[frequency]
    future_idx = pd.date_range(series.index[-1], periods=horizon + 1, freq=freq)[1:]
    pred: np.ndarray
    resid: np.ndarray
    model_name = "Linear Regression (fallback)"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            use_season = len(series) >= 2 * seasonal and seasonal <= 12 and (series > 0).all()
            if len(series) < 6:
                raise ValueError("series too short for Holt-Winters")
            hw = ExponentialSmoothing(
                series.values,
                trend="add",
                damped_trend=True,
                seasonal="add" if use_season else None,
                seasonal_periods=seasonal if use_season else None,
                initialization_method="estimated",
            ).fit()
            pred = np.asarray(hw.forecast(horizon), dtype=float)
            resid = np.asarray(hw.resid, dtype=float)
            if not np.isfinite(pred).all():
                raise ValueError("non-finite forecast")
            model_name = "Holt-Winters" + (" (seasonal)" if use_season else " (damped trend)")
    except Exception:
        pred, resid = _linear(series, horizon)

    sigma = float(np.nanstd(resid)) if len(resid) else 0.0
    width = 1.96 * sigma * np.sqrt(np.arange(1, horizon + 1))
    forecast = pd.Series(pred, index=future_idx)
    lower = pd.Series(pred - width, index=future_idx)
    upper = pd.Series(pred + width, index=future_idx)

    prev = float(series.iloc[-horizon:].sum()) if len(series) >= horizon else float(series.sum())
    total = float(forecast.sum())
    growth = ((total - prev) / abs(prev) * 100) if prev else float("nan")
    kpis = {"predicted_total": total, "previous_total": prev, "growth_pct": growth}
    return ForecastResult(series, forecast, lower, upper, model_name, kpis)


def forecast_figure(result: ForecastResult, metric: str) -> go.Figure:
    """Plotly chart: actuals, dashed forecast and shaded confidence band."""
    h, f = result.history, result.forecast
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h.index, y=h.values, name="Actual", line=dict(color="#4F46E5", width=2.5)))
    fig.add_trace(go.Scatter(x=list(f.index) + list(f.index[::-1]),
                             y=list(result.upper.values) + list(result.lower.values[::-1]),
                             fill="toself", fillcolor="rgba(16,185,129,0.15)", line=dict(width=0),
                             name="95% interval", hoverinfo="skip"))
    fx = [h.index[-1]] + list(f.index)
    fy = [h.values[-1]] + list(f.values)
    fig.add_trace(go.Scatter(x=fx, y=fy, name="Forecast", line=dict(color="#10B981", width=2.5, dash="dash")))
    fig.update_layout(template="plotly_white", title=f"{metric}: history & forecast ({result.model})",
                      margin=dict(l=20, r=20, t=50, b=20), hovermode="x unified")
    return fig
