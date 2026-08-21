"""Turn a raw cash-flow forecast into what an owner actually needs to act on.

A forecast of daily net cash flow isn't itself useful to a business owner --
what they need is: how many days of cash are left, the specific date a
crunch would hit, which weeks are risky even if the forecast is a little
optimistic, and whether anything unusual is happening in spending right now.
That's what this module computes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RunwayResult:
    balances: pd.DataFrame  # date, balance, lower_balance, upper_balance
    crunch_date: pd.Timestamp | None
    lead_time_days: int | None
    crunch_date_worst_case: pd.Timestamp | None


def compute_runway(
    current_balance: float,
    forecast: pd.DataFrame,
    threshold: float = 0.0,
    as_of_date: pd.Timestamp | None = None,
) -> RunwayResult:
    """Project the running balance forward from `current_balance` using a
    forecast of daily net cash flow (columns: date, forecast, lower, upper).

    Two crunch dates are tracked, not one:
    - `crunch_date`: first day the central (point) forecast balance dips
      below `threshold`.
    - `crunch_date_worst_case`: first day the LOWER confidence balance dips
      below `threshold` -- i.e. the earliest a crunch could plausibly hit if
      the forecast is optimistic. An owner should plan around this one, not
      just the point estimate.

    `lead_time_days` is measured from `as_of_date` (defaults to the day
    before the forecast starts, i.e. "today") to `crunch_date`, since that's
    the number that actually matters to an owner: how much runway do I have
    left to react.
    """
    f = forecast.sort_values("date").reset_index(drop=True)
    if as_of_date is None:
        as_of_date = f["date"].min() - pd.Timedelta(days=1)

    balances = pd.DataFrame(
        {
            "date": f["date"],
            "balance": current_balance + f["forecast"].cumsum(),
            "lower_balance": current_balance + f["lower"].cumsum(),
            "upper_balance": current_balance + f["upper"].cumsum(),
        }
    )

    crunch_date = _first_breach_date(balances, "balance", threshold)
    crunch_date_worst_case = _first_breach_date(balances, "lower_balance", threshold)

    lead_time_days = (
        int((crunch_date - as_of_date).days) if crunch_date is not None else None
    )

    return RunwayResult(
        balances=balances,
        crunch_date=crunch_date,
        lead_time_days=lead_time_days,
        crunch_date_worst_case=crunch_date_worst_case,
    )


def _first_breach_date(balances: pd.DataFrame, col: str, threshold: float):
    breaches = balances.index[balances[col] < threshold]
    return balances.loc[breaches[0], "date"] if len(breaches) else None


def flag_high_risk_weeks(balances: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
    """Group the runway projection into calendar weeks and flag any week
    where the LOWER-band balance dips below `threshold` at any point --
    weeks that are risky even in a worse-than-expected scenario, which is a
    strictly larger (and more useful for early warning) set than weeks
    where only the central forecast fails.
    """
    b = balances.copy()
    b["week_start"] = b["date"] - pd.to_timedelta(b["date"].dt.weekday, unit="D")
    weekly = (
        b.groupby("week_start")
        .agg(min_balance=("balance", "min"), min_lower_balance=("lower_balance", "min"))
        .reset_index()
    )
    weekly["high_risk"] = weekly["min_lower_balance"] < threshold
    weekly["central_forecast_risk"] = weekly["min_balance"] < threshold
    return weekly[weekly["high_risk"]].reset_index(drop=True)


def _periodic_zscore(outflow: pd.Series, period_labels: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Z-score of each value against its own history at the same point in a
    period (e.g. same weekday, or same day-of-month), using only PAST
    occurrences of that period (`shift(1)` before the rolling window --
    same no-leakage discipline as features.py).

    The denominator is floored at a small fraction of the baseline mean (or
    a flat dollar minimum) so a period with a perfectly flat history --
    std of exactly zero -- doesn't turn the first deviation into a
    division-by-zero "infinite" spike.
    """
    shifted = outflow.groupby(period_labels).shift(1)
    mean = shifted.groupby(period_labels).transform(
        lambda s: s.rolling(window=window, min_periods=min_periods).mean()
    )
    std = shifted.groupby(period_labels).transform(
        lambda s: s.rolling(window=window, min_periods=min_periods).std()
    )
    floor = np.maximum(mean.abs() * 0.05, 25.0)
    return (outflow - mean) / std.clip(lower=floor)


def detect_anomalies(
    daily_flows: pd.DataFrame,
    window: int = 8,
    dom_window: int = 6,
    z_thresh: float = 3.0,
) -> pd.DataFrame:
    """Flag days whose total outflow is an unusual spike vs. that same
    business's own recent baseline.

    Deliberately built on the raw `outflow` total (not `net`): mixing in
    inflow would make a big revenue day look like a spending anomaly by
    sign alone.

    A small business's big recurring costs are anchored to a period, but
    not always the SAME period: payroll and supplier orders repeat on a
    fixed weekday (every Friday, every Tuesday); rent repeats on a fixed
    day-of-month (the 1st) whose weekday is different every time. A single
    weekday-conditioned baseline handles the first case but flags rent as
    "anomalous" every month, since day-of-month=1 only coincides with any
    given weekday about once every seven months. So a day is scored against
    BOTH a same-weekday baseline and a same-day-of-month baseline, and only
    flagged if it's an outlier under whichever one explains it better --
    i.e. it doesn't match a weekly rhythm *or* a monthly one.

    `window` / `dom_window` are counts of PAST OCCURRENCES to look back
    over (window=8 ~ 8 weeks of same-weekday history; dom_window=6 ~ 6
    months of same-day-of-month history).
    """
    d = daily_flows.sort_values("date").reset_index(drop=True).copy()
    weekday = d["date"].dt.weekday
    day_of_month = d["date"].dt.day

    weekday_z = _periodic_zscore(d["outflow"], weekday, window, max(3, window // 2))
    dom_z = _periodic_zscore(d["outflow"], day_of_month, dom_window, max(2, dom_window // 2))

    d["z_score"] = pd.concat([weekday_z, dom_z], axis=1).min(axis=1, skipna=True)
    d["is_anomaly"] = d["z_score"].gt(z_thresh).fillna(False)

    return d.loc[d["is_anomaly"], ["date", "outflow", "z_score"]].reset_index(drop=True)


def build_alert_report(
    current_balance: float,
    forecast: pd.DataFrame,
    daily_flows: pd.DataFrame,
    threshold: float = 0.0,
    as_of_date: pd.Timestamp | None = None,
    anomaly_window: int = 8,
    anomaly_dom_window: int = 6,
    anomaly_z: float = 3.0,
) -> dict:
    """Convenience wrapper that runs the full alert pipeline and returns
    everything the dashboard needs in one call.
    """
    runway = compute_runway(current_balance, forecast, threshold, as_of_date)
    return {
        "runway": runway,
        "high_risk_weeks": flag_high_risk_weeks(runway.balances, threshold),
        "anomalies": detect_anomalies(
            daily_flows, window=anomaly_window, dom_window=anomaly_dom_window, z_thresh=anomaly_z
        ),
    }
