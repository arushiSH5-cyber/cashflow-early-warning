import numpy as np
import pandas as pd

from src.features import (
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    build_feature_frame,
)


def _toy_daily(n=60):
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"date": dates, "net": rng.normal(0, 100, size=n)})


def test_lag_features_only_use_past_values():
    daily = _toy_daily()
    out = add_lag_features(daily, col="net", lags=(1, 7))
    # lag_1 at row i must equal the raw value at row i-1, never row i itself.
    for i in range(7, len(out)):
        assert out.loc[i, "lag_1"] == daily.loc[i - 1, "net"]
        assert out.loc[i, "lag_7"] == daily.loc[i - 7, "net"]


def test_rolling_features_use_only_prior_days():
    daily = _toy_daily()
    out = add_rolling_features(daily, col="net", windows=(7,))
    # Manually compute the same rolling mean using only the 7 days strictly
    # before row i (indices i-7..i-1) and compare -- row i's own value must
    # never enter its own rolling window.
    for i in range(10, len(out)):
        window_vals = daily["net"].iloc[i - 7 : i]
        assert np.isclose(out.loc[i, "roll_mean_7"], window_vals.mean())


def test_rolling_window_does_not_include_row_i_by_index():
    daily = _toy_daily()
    out = add_rolling_features(daily, col="net", windows=(5,))
    shifted = daily["net"].shift(1)
    expected = shifted.rolling(window=5, min_periods=2).mean()
    pd.testing.assert_series_equal(out["roll_mean_5"], expected, check_names=False)


def test_calendar_features_basic_correctness():
    daily = _toy_daily(14)
    out = add_calendar_features(daily)
    assert (out["is_weekend"] == (out["day_of_week"] >= 5).astype(int)).all()
    assert out["day_of_week"].between(0, 6).all()


def test_build_feature_frame_target_is_future_value_not_current():
    daily = _toy_daily(60)
    out = build_feature_frame(daily, col="net", horizon=1)
    # Re-merge on date to check target[t] == net[t+1] in the original series.
    net_by_date = daily.set_index("date")["net"]
    for _, row in out.iterrows():
        future_date = row["date"] + pd.Timedelta(days=1)
        assert future_date in net_by_date.index
        assert np.isclose(row["target"], net_by_date.loc[future_date])


def test_build_feature_frame_drops_rows_without_full_history():
    daily = _toy_daily(60)
    out = build_feature_frame(daily, col="net", horizon=1)
    assert out.isna().sum().sum() == 0
    assert len(out) < len(daily)
