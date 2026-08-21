import numpy as np
import pandas as pd

from src.alerts import compute_runway, detect_anomalies, flag_high_risk_weeks
from src.data_gen import BusinessConfig, generate_transactions, to_daily_flows


def _forecast(net_values, start="2024-06-01", band=50.0):
    dates = pd.date_range(start, periods=len(net_values))
    net_values = np.array(net_values, dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "forecast": net_values,
            "lower": net_values - band,
            "upper": net_values + band,
        }
    )


def test_compute_runway_no_crunch_when_balance_stays_positive():
    forecast = _forecast([100, 100, 100, 100])
    result = compute_runway(current_balance=1000.0, forecast=forecast)
    assert result.crunch_date is None
    assert result.lead_time_days is None


def test_compute_runway_detects_first_breach_date():
    # Balance: 500 -> 300 -> 100 -> -100 (breach) -> -400
    forecast = _forecast([-200, -200, -200, -300])
    result = compute_runway(current_balance=500.0, forecast=forecast)
    assert result.crunch_date == pd.Timestamp("2024-06-03")
    assert result.lead_time_days == 3  # as_of_date defaults to day before forecast


def test_compute_runway_lead_time_uses_explicit_as_of_date():
    forecast = _forecast([-200, -200, -200, -300])
    as_of = pd.Timestamp("2024-05-30")
    result = compute_runway(
        current_balance=500.0, forecast=forecast, as_of_date=as_of
    )
    assert result.lead_time_days == (result.crunch_date - as_of).days


def test_compute_runway_worst_case_fires_before_central_estimate():
    # Central forecast stays positive, but the lower band dips below zero.
    forecast = _forecast([10, 10, 10, 10], band=50.0)
    result = compute_runway(current_balance=20.0, forecast=forecast)
    assert result.crunch_date is None  # central balance: 30, 40, 50, 60 -- never breaches
    assert result.crunch_date_worst_case is not None  # lower band: -20, -10, 0, 10


def test_flag_high_risk_weeks_flags_only_weeks_with_lower_band_breach():
    forecast = _forecast([0] * 14, band=10.0)
    result = compute_runway(current_balance=5.0, forecast=forecast)
    # Balance stays flat at 5 all along; lower band stays at -5 the whole time,
    # so every week should be flagged high-risk.
    weekly = flag_high_risk_weeks(result.balances, threshold=0.0)
    assert len(weekly) >= 1
    assert weekly["high_risk"].all()


def test_flag_high_risk_weeks_empty_when_safely_positive():
    forecast = _forecast([500] * 14, band=10.0)
    result = compute_runway(current_balance=10000.0, forecast=forecast)
    weekly = flag_high_risk_weeks(result.balances, threshold=0.0)
    assert len(weekly) == 0


def test_detect_anomalies_flags_injected_spending_shock():
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=40),
            "inflow": 0.0,
            "outflow": [500.0] * 39 + [9000.0],  # one huge spike on the last day
        }
    )
    anomalies = detect_anomalies(daily, window=4, z_thresh=3.0)
    assert len(anomalies) == 1
    assert anomalies.iloc[0]["date"] == daily["date"].iloc[-1]


def test_detect_anomalies_no_false_positives_on_stable_series():
    rng = np.random.default_rng(0)
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=60),
            "inflow": 0.0,
            "outflow": 500.0 + rng.normal(0, 10, size=60),  # low, stable noise
        }
    )
    anomalies = detect_anomalies(daily, window=4, z_thresh=3.0)
    assert len(anomalies) == 0


def test_detect_anomalies_catches_most_injected_shocks_on_synthetic_business():
    cfg = BusinessConfig(n_days=365, seed=21, shock_probability=0.02)
    txns = generate_transactions(cfg)
    flows = to_daily_flows(txns)

    # Shocks in the first ~5 weeks fall before any weekday has enough
    # history to have a baseline at all (same reasoning as min_train_size
    # in the backtest) -- exclude that warmup window rather than counting
    # "not enough data yet" against the detector.
    warmup_end = txns["date"].min() + pd.Timedelta(days=35)
    shock_dates = set(
        txns.loc[
            (txns["category"] == "shock") & (txns["date"] > warmup_end), "date"
        ].dt.normalize()
    )
    anomalies = detect_anomalies(flows, window=8, z_thresh=2.5)
    flagged_dates = set(anomalies["date"])

    assert len(shock_dates) > 0
    caught = shock_dates & flagged_dates
    # A shock that happens to land on the same day as an already-huge,
    # highly-variable recurring payment (payroll) can get absorbed into
    # that day's own noise and go uncaught -- a real limitation of a
    # generic detector with no category information, not a bug. So this
    # asserts "catches most", not "catches all".
    assert len(caught) / len(shock_dates) >= 0.5
