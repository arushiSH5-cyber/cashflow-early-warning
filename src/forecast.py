"""Forecasting models for daily net cash flow.

Two approaches are implemented on purpose, not one:

- SARIMA (statsmodels): a classical time-series model that only looks at the
  series' own autocorrelation and weekly seasonality. Cheap, interpretable,
  and a fair baseline -- if a business's cash flow is basically "the same
  pattern every week plus drift", SARIMA should already do well.
- LightGBM: a gradient-boosting regressor over engineered lag/rolling/
  calendar features (src/features.py). It can pick up interactions a linear
  time-series model can't (e.g. "the Friday after a big supplier week tends
  to be tighter"), at the cost of needing more history and being a step
  further from an owner's mental model of "why".

We chose SARIMA over Prophet for the classical baseline: Prophet's backend
(cmdstanpy) needs a compiled Stan toolchain fetched at install time, which
isn't guaranteed to succeed in an offline or restricted environment. SARIMA
via statsmodels has no such dependency and is just as legitimate a classical
baseline for a business's weekly-seasonal cash flow.

Both models are compared with a walk-forward (time-ordered) backtest --
never a shuffled/random split. A shuffled split would let the model train on
days *after* the days it's being tested on, which is exactly the kind of
leakage that makes a backtest lie about how the model would have performed
in production. See `walk_forward_backtest` and tests/test_forecast.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.features import (
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    build_feature_frame,
    get_feature_columns,
)

DEFAULT_SARIMA_ORDER = (1, 1, 1)
DEFAULT_SARIMA_SEASONAL_ORDER = (1, 0, 1, 7)  # weekly seasonality on daily data

DEFAULT_LGB_PARAMS = dict(
    n_estimators=200,
    num_leaves=15,
    learning_rate=0.05,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1,
)


def mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def mape(y_true, y_pred, floor: float = 100.0) -> float:
    """Mean absolute percentage error, with the denominator floored.

    Daily *net* cash flow crosses zero constantly (it's inflow minus
    outflow), so a raw MAPE blows up on days where the true value happens
    to be near zero. Flooring the denominator at `floor` dollars (a
    business-meaningful "don't-care" buffer, not a statistical trick)
    keeps the metric from being dominated by those days.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), floor)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


def fit_predict_sarima(
    train_daily: pd.DataFrame,
    horizon: int,
    order=DEFAULT_SARIMA_ORDER,
    seasonal_order=DEFAULT_SARIMA_SEASONAL_ORDER,
    alpha: float = 0.2,
) -> pd.DataFrame:
    """Fit SARIMA on `train_daily` (columns: date, net) and forecast forward.

    Returns a DataFrame [date, forecast, lower, upper] covering the
    `horizon` days immediately following the last training date, where
    lower/upper are a (1-alpha) confidence band from the model's own
    state-space uncertainty.
    """
    series = train_daily.set_index("date")["net"].asfreq("D")
    model = SARIMAX(
        series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fit = model.fit(disp=False)
    fc = fit.get_forecast(steps=horizon)
    mean = fc.predicted_mean
    ci = fc.conf_int(alpha=alpha)
    return pd.DataFrame(
        {
            "date": mean.index,
            "forecast": mean.values,
            "lower": ci.iloc[:, 0].values,
            "upper": ci.iloc[:, 1].values,
        }
    ).reset_index(drop=True)


def _next_day_features(history: pd.DataFrame, next_date: pd.Timestamp) -> pd.DataFrame:
    """Build one row of model features for `next_date`, given only the
    `net` history strictly before it (columns: date, net).
    """
    extended = pd.concat(
        [history, pd.DataFrame({"date": [next_date], "net": [np.nan]})],
        ignore_index=True,
    )
    feat = add_calendar_features(extended)
    feat = add_lag_features(feat, col="net")
    feat = add_rolling_features(feat, col="net")
    row = feat.iloc[[-1]]
    return row[get_feature_columns(feat)]


def fit_predict_lightgbm(
    train_daily: pd.DataFrame,
    horizon: int,
    params: dict | None = None,
    z: float = 1.28,
) -> pd.DataFrame:
    """Fit LightGBM on `train_daily` (columns: date, net) and forecast
    forward recursively: each day's prediction is fed back in as history
    so the next day's lag/rolling features can be computed, since the real
    future values obviously aren't available at forecast time.

    Returns a DataFrame [date, forecast, lower, upper]. The confidence band
    is approximate: training-residual std, widened by sqrt(step) to reflect
    that recursive forecasts compound uncertainty the further out they go.
    """
    params = params or DEFAULT_LGB_PARAMS
    feat_frame = build_feature_frame(train_daily, col="net", horizon=1)
    feature_cols = get_feature_columns(feat_frame)
    X_train, y_train = feat_frame[feature_cols], feat_frame["target"]

    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    resid_std = float(np.std(y_train.values - model.predict(X_train)))

    history = train_daily[["date", "net"]].copy()
    last_date = history["date"].max()

    dates, preds, lowers, uppers = [], [], [], []
    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        x_row = _next_day_features(history, next_date)
        pred = float(model.predict(x_row)[0])
        band = z * resid_std * np.sqrt(step)

        dates.append(next_date)
        preds.append(pred)
        lowers.append(pred - band)
        uppers.append(pred + band)
        history = pd.concat(
            [history, pd.DataFrame({"date": [next_date], "net": [pred]})],
            ignore_index=True,
        )

    return pd.DataFrame({"date": dates, "forecast": preds, "lower": lowers, "upper": uppers})


def forecast_future(
    daily: pd.DataFrame, horizon: int, model: str = "lightgbm", **kwargs
) -> pd.DataFrame:
    """Train on ALL of `daily` and forecast `horizon` days past its end --
    what the dashboard uses, as opposed to `walk_forward_backtest`, which
    holds out data to evaluate historical accuracy.
    """
    if model == "lightgbm":
        return fit_predict_lightgbm(daily, horizon, **kwargs)
    if model == "sarima":
        return fit_predict_sarima(daily, horizon, **kwargs)
    raise ValueError(f"Unknown model: {model!r}")


@dataclass
class BacktestFold:
    fold: int
    train_end_date: pd.Timestamp
    test_start_date: pd.Timestamp
    test_end_date: pd.Timestamp
    y_true: np.ndarray
    y_pred: np.ndarray
    mae: float
    mape: float


def walk_forward_backtest(
    daily: pd.DataFrame,
    model_fn,
    horizon: int = 14,
    n_splits: int = 5,
    min_train_size: int = 180,
) -> list[BacktestFold]:
    """Time-ordered ("walk-forward") backtest -- the only valid way to
    evaluate a forecaster meant to predict the future.

    For each fold, the model is trained ONLY on rows strictly before the
    test window (`daily.iloc[:train_end]`) and evaluated on the `horizon`
    rows immediately after it. Fold cutoffs advance forward through the
    series -- there is no shuffling, no k-fold, no random split. This is
    what makes it impossible for a fold's training data to contain
    information from its own test window or any later date.

    tests/test_forecast.py asserts this directly: for every fold,
    train_end_date < test_start_date, and the train/test row ranges never
    overlap.
    """
    daily = daily.sort_values("date").reset_index(drop=True)
    n = len(daily)
    max_train_end = n - horizon
    if max_train_end <= min_train_size:
        raise ValueError(
            "Not enough data for the requested horizon/min_train_size: "
            f"have {n} rows, need > {min_train_size + horizon}."
        )

    train_end_indices = sorted(
        set(np.linspace(min_train_size, max_train_end, n_splits, dtype=int))
    )

    folds = []
    for i, train_end in enumerate(train_end_indices):
        train = daily.iloc[:train_end]
        test = daily.iloc[train_end : train_end + horizon]
        if len(test) < horizon:
            continue
        preds = model_fn(train, horizon)
        y_true = test["net"].values
        y_pred = preds["forecast"].values
        folds.append(
            BacktestFold(
                fold=i,
                train_end_date=train["date"].max(),
                test_start_date=test["date"].min(),
                test_end_date=test["date"].max(),
                y_true=y_true,
                y_pred=y_pred,
                mae=mae(y_true, y_pred),
                mape=mape(y_true, y_pred),
            )
        )
    return folds


def aggregate_backtest(folds: list[BacktestFold]) -> dict:
    all_true = np.concatenate([f.y_true for f in folds])
    all_pred = np.concatenate([f.y_pred for f in folds])
    return {
        "mae": mae(all_true, all_pred),
        "mape": mape(all_true, all_pred),
        "n_folds": len(folds),
        "per_fold_mae": [round(f.mae, 2) for f in folds],
        "per_fold_mape": [round(f.mape, 2) for f in folds],
    }


def compare_models(
    daily: pd.DataFrame,
    horizon: int = 14,
    n_splits: int = 5,
    min_train_size: int = 180,
    sarima_kwargs: dict | None = None,
    lgb_kwargs: dict | None = None,
) -> dict:
    """Run the same walk-forward backtest for both models and return their
    aggregate + per-fold metrics side by side.
    """
    sarima_kwargs = sarima_kwargs or {}
    lgb_kwargs = lgb_kwargs or {}

    sarima_folds = walk_forward_backtest(
        daily,
        lambda train, h: fit_predict_sarima(train, h, **sarima_kwargs),
        horizon,
        n_splits,
        min_train_size,
    )
    lgb_folds = walk_forward_backtest(
        daily,
        lambda train, h: fit_predict_lightgbm(train, h, **lgb_kwargs),
        horizon,
        n_splits,
        min_train_size,
    )

    return {
        "sarima": aggregate_backtest(sarima_folds),
        "lightgbm": aggregate_backtest(lgb_folds),
        "sarima_folds": sarima_folds,
        "lightgbm_folds": lgb_folds,
    }
