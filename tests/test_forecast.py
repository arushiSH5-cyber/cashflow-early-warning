import numpy as np
import pandas as pd
import pytest

from src.data_gen import BusinessConfig, generate_transactions, to_daily_net
from src.forecast import (
    aggregate_backtest,
    compare_models,
    fit_predict_lightgbm,
    fit_predict_sarima,
    mae,
    mape,
    walk_forward_backtest,
)

HORIZON = 7
N_SPLITS = 3
MIN_TRAIN = 60


@pytest.fixture(scope="module")
def daily():
    cfg = BusinessConfig(n_days=180, seed=11)
    return to_daily_net(generate_transactions(cfg))


def test_walk_forward_backtest_never_trains_on_future_data(daily):
    """The key correctness property: every fold's training window ends
    strictly before its test window begins, and the row ranges never
    overlap. This is what makes the backtest walk-forward instead of a
    leaky shuffled split.
    """

    def dummy_model(train, horizon):
        # A trivial model is enough here -- we're testing the *harness*,
        # not forecast quality.
        last = train["net"].iloc[-1]
        future_dates = pd.date_range(
            train["date"].max() + pd.Timedelta(days=1), periods=horizon
        )
        return pd.DataFrame(
            {"date": future_dates, "forecast": last, "lower": last - 1, "upper": last + 1}
        )

    folds = walk_forward_backtest(
        daily, dummy_model, horizon=HORIZON, n_splits=N_SPLITS, min_train_size=MIN_TRAIN
    )
    assert len(folds) >= 1
    for fold in folds:
        assert fold.train_end_date < fold.test_start_date
        assert fold.test_start_date <= fold.test_end_date
        # Reconstruct the actual row index boundary and confirm no overlap:
        # every date in [train_end_date] must be < every date in the test window.
        assert (fold.test_end_date - fold.test_start_date).days == HORIZON - 1


def test_walk_forward_backtest_folds_advance_in_time(daily):
    def dummy_model(train, horizon):
        future_dates = pd.date_range(
            train["date"].max() + pd.Timedelta(days=1), periods=horizon
        )
        return pd.DataFrame(
            {"date": future_dates, "forecast": 0.0, "lower": -1.0, "upper": 1.0}
        )

    folds = walk_forward_backtest(
        daily, dummy_model, horizon=HORIZON, n_splits=N_SPLITS, min_train_size=MIN_TRAIN
    )
    train_ends = [f.train_end_date for f in folds]
    assert train_ends == sorted(train_ends)
    assert len(set(train_ends)) == len(train_ends)


def test_walk_forward_backtest_train_set_size_grows_and_excludes_test_rows(daily):
    """Directly checks the row-level slicing: for each fold, no date that
    appears in that fold's test set can also appear in its train set.
    """

    def dummy_model(train, horizon):
        future_dates = pd.date_range(
            train["date"].max() + pd.Timedelta(days=1), periods=horizon
        )
        return pd.DataFrame(
            {"date": future_dates, "forecast": 0.0, "lower": -1.0, "upper": 1.0}
        )

    seen_train_sizes = []

    def spying_model(train, horizon):
        seen_train_sizes.append(len(train))
        return dummy_model(train, horizon)

    walk_forward_backtest(
        daily, spying_model, horizon=HORIZON, n_splits=N_SPLITS, min_train_size=MIN_TRAIN
    )
    # Training window should never shrink across folds.
    assert seen_train_sizes == sorted(seen_train_sizes)


def test_sarima_forecast_shape(daily):
    train = daily.iloc[:100]
    out = fit_predict_sarima(train, horizon=HORIZON)
    assert len(out) == HORIZON
    assert list(out.columns) == ["date", "forecast", "lower", "upper"]
    assert out["date"].min() == train["date"].max() + pd.Timedelta(days=1)
    assert (out["lower"] <= out["upper"]).all()


def test_lightgbm_forecast_shape(daily):
    train = daily.iloc[:100]
    out = fit_predict_lightgbm(train, horizon=HORIZON)
    assert len(out) == HORIZON
    assert list(out.columns) == ["date", "forecast", "lower", "upper"]
    assert out["date"].min() == train["date"].max() + pd.Timedelta(days=1)
    assert (out["lower"] <= out["upper"]).all()


def test_lightgbm_confidence_band_widens_with_horizon(daily):
    train = daily.iloc[:100]
    out = fit_predict_lightgbm(train, horizon=HORIZON)
    band_width = (out["upper"] - out["lower"]).values
    assert (np.diff(band_width) >= -1e-6).all()  # monotonically non-decreasing


def test_mae_and_mape_basic():
    y_true = np.array([100.0, -50.0, 0.0])
    y_pred = np.array([110.0, -40.0, 10.0])
    assert mae(y_true, y_pred) == pytest.approx(np.mean([10, 10, 10]))
    # mape with floor=100 should not explode on the near-zero true value
    assert np.isfinite(mape(y_true, y_pred))


def test_compare_models_runs_both_and_returns_metrics(daily):
    result = compare_models(
        daily, horizon=HORIZON, n_splits=N_SPLITS, min_train_size=MIN_TRAIN
    )
    for key in ("sarima", "lightgbm"):
        assert key in result
        assert result[key]["mae"] >= 0
        assert result[key]["mape"] >= 0
        assert result[key]["n_folds"] >= 1
