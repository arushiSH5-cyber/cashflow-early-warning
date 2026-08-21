"""Feature engineering for the daily net-cash-flow forecasting model.

The gradient-boosting model has no built-in notion of "time" — it only sees
whatever columns we hand it. So we manually encode the signal a business
owner intuitively uses to anticipate cash flow: recent history (lags),
recent trend/volatility (rolling stats), and calendar structure (payroll
falls on paydays, rent falls on the 1st, weekends are slower for revenue).

Every feature at row `t` is built strictly from data at or before `t`
(lag >= 1, rolling windows shifted by 1 day). This is what makes the
walk-forward backtest in forecast.py valid — see test_features.py, which
asserts no feature ever "knows" about its own or a future day's value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 7, 14, 21, 30)
ROLLING_WINDOWS = (7, 14, 30)


def add_lag_features(df: pd.DataFrame, col: str = "net", lags=LAGS) -> pd.DataFrame:
    """Add net-cash-flow values from `lag` days ago as columns lag_{n}."""
    out = df.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out[col].shift(lag)
    return out


def add_rolling_features(
    df: pd.DataFrame, col: str = "net", windows=ROLLING_WINDOWS
) -> pd.DataFrame:
    """Add rolling mean/std of net cash flow, computed on data strictly
    before the current row (shift(1) before rolling) to avoid leakage.
    """
    out = df.copy()
    shifted = out[col].shift(1)
    for w in windows:
        out[f"roll_mean_{w}"] = shifted.rolling(window=w, min_periods=max(2, w // 2)).mean()
        out[f"roll_std_{w}"] = shifted.rolling(window=w, min_periods=max(2, w // 2)).std()
    return out


def add_calendar_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add calendar features that mirror why a small business's cash flow
    moves on the days it does: paydays, rent day, weekday seasonality.
    """
    out = df.copy()
    dt = out[date_col]
    out["day_of_week"] = dt.dt.weekday
    out["day_of_month"] = dt.dt.day
    out["month"] = dt.dt.month
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_month_start"] = dt.dt.is_month_start.astype(int)
    out["is_month_end"] = dt.dt.is_month_end.astype(int)
    out["is_rent_day"] = (out["day_of_month"] == 1).astype(int)
    out["is_friday"] = (out["day_of_week"] == 4).astype(int)
    return out


def build_feature_frame(
    daily: pd.DataFrame,
    col: str = "net",
    date_col: str = "date",
    horizon: int = 1,
) -> pd.DataFrame:
    """Build the full model-ready frame: features (lag/rolling/calendar) plus
    a `target` column equal to `net` shifted `horizon` days into the future
    (i.e. what we're trying to predict, aligned so training is supervised).

    Rows without enough history for the longest lag, or without a future
    value for the target, are dropped (unavoidable edge effect of lag/lead
    features on a finite series).
    """
    out = add_calendar_features(daily, date_col=date_col)
    out = add_lag_features(out, col=col)
    out = add_rolling_features(out, col=col)
    out["target"] = out[col].shift(-horizon)

    feature_cols = [c for c in out.columns if c.startswith(("lag_", "roll_", "is_", "day_", "month"))]
    out = out.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("lag_", "roll_", "is_", "day_", "month"))]
