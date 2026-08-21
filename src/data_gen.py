"""Synthetic transaction generator for a small business.

Real transaction histories are hard to get (privacy, access), so this module
simulates a realistic one from a small set of business parameters. The goal
is that the whole repo runs end-to-end with zero external data, while still
producing a series that *looks* like a real small business: predictable
fixed costs, lumpy but growing revenue, weekly/seasonal patterns, and noise.

A business fails on cash timing, not accounting profit, so the simulator is
built around the two things that actually create timing gaps:
  - outflows that are large, recurring, and date-anchored (payroll, rent,
    suppliers) — the business does not get to choose when these land.
  - inflows that are smaller, irregular, and demand-driven (customer
    payments) — these drift with seasonality and don't arrive on a schedule.

Also supports loading a real CSV of transactions via `load_transactions`,
so the same downstream pipeline (features/forecast/alerts) works on either
synthetic or real data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["date", "amount", "category", "type"]


@dataclass
class BusinessConfig:
    """Parameters describing a small business's cash-flow shape.

    Amounts are all positive; `type` (inflow/outflow) carries the sign.
    Defaults describe a small retail/services business with ~10 employees.
    """

    start_date: str = "2023-01-01"
    n_days: int = 730
    seed: int = 42

    # Fixed outflows
    monthly_rent: float = 6500.0
    rent_day_of_month: int = 1

    biweekly_payroll: float = 22000.0
    payroll_weekday: int = 4  # Friday

    # Suppliers: irregular but roughly weekly, scaled with recent sales
    weekly_supplier_base: float = 4000.0
    supplier_noise_std: float = 800.0

    # Revenue: daily customer inflows
    daily_revenue_base: float = 1800.0
    revenue_weekday_multipliers: tuple = (0.7, 0.85, 0.9, 1.0, 1.3, 1.6, 1.0)
    # Mon .. Sun

    annual_growth_rate: float = 0.15  # revenue drifts up over the sim
    seasonality_amplitude: float = 0.35  # holiday-season style bump
    seasonality_peak_day_of_year: int = 330  # late Nov / Dec bump

    revenue_noise_std: float = 350.0

    # Occasional irregular large expenses (equipment, repairs, taxes)
    shock_probability: float = 0.01  # per day
    shock_min: float = 1500.0
    shock_max: float = 9000.0

    starting_balance: float = 40000.0

    extra: dict = field(default_factory=dict)


def _seasonal_factor(day_of_year: int, peak_day: int, amplitude: float) -> float:
    """Smooth single-peak seasonal multiplier via a shifted cosine, in [1-a, 1+a]."""
    angle = 2 * np.pi * (day_of_year - peak_day) / 365.0
    return 1.0 + amplitude * np.cos(angle)


def generate_transactions(config: BusinessConfig | None = None) -> pd.DataFrame:
    """Simulate a daily transaction ledger for one small business.

    Returns a long-format DataFrame with one row per transaction:
    columns = [date, amount, category, type, description], amount > 0 always,
    `type` in {"inflow", "outflow"}.
    """
    cfg = config or BusinessConfig()
    rng = np.random.default_rng(cfg.seed)

    start = pd.Timestamp(cfg.start_date)
    dates = [start + timedelta(days=i) for i in range(cfg.n_days)]

    rows = []
    recent_daily_revenue = cfg.daily_revenue_base  # tracks sales for supplier scaling

    for i, d in enumerate(dates):
        weekday = d.weekday()  # 0=Mon
        day_of_year = d.dayofyear
        years_elapsed = i / 365.0

        # --- Revenue (inflow), every day ---
        growth = (1 + cfg.annual_growth_rate) ** years_elapsed
        seasonal = _seasonal_factor(
            day_of_year, cfg.seasonality_peak_day_of_year, cfg.seasonality_amplitude
        )
        weekday_mult = cfg.revenue_weekday_multipliers[weekday]
        noise = rng.normal(0, cfg.revenue_noise_std)
        revenue = max(
            0.0, cfg.daily_revenue_base * growth * seasonal * weekday_mult + noise
        )
        recent_daily_revenue = 0.9 * recent_daily_revenue + 0.1 * revenue
        rows.append(
            {
                "date": d,
                "amount": round(revenue, 2),
                "category": "revenue",
                "type": "inflow",
                "description": "Daily customer sales",
            }
        )

        # --- Rent (outflow), monthly, anchored to a day-of-month ---
        if d.day == cfg.rent_day_of_month:
            rows.append(
                {
                    "date": d,
                    "amount": round(cfg.monthly_rent, 2),
                    "category": "rent",
                    "type": "outflow",
                    "description": "Monthly rent",
                }
            )

        # --- Payroll (outflow), biweekly on a fixed weekday ---
        if weekday == cfg.payroll_weekday and (i // 7) % 2 == 0:
            rows.append(
                {
                    "date": d,
                    "amount": round(cfg.biweekly_payroll, 2),
                    "category": "payroll",
                    "type": "outflow",
                    "description": "Biweekly payroll run",
                }
            )

        # --- Suppliers (outflow), roughly weekly, scaled with recent sales ---
        if weekday == 1 and rng.random() < 0.9:  # most Tuesdays
            scale = recent_daily_revenue / max(cfg.daily_revenue_base, 1e-6)
            supplier_amt = max(
                0.0,
                cfg.weekly_supplier_base * scale
                + rng.normal(0, cfg.supplier_noise_std),
            )
            rows.append(
                {
                    "date": d,
                    "amount": round(supplier_amt, 2),
                    "category": "suppliers",
                    "type": "outflow",
                    "description": "Inventory / supplier restock",
                }
            )

        # --- Occasional shocks (outflow): equipment, repairs, taxes ---
        if rng.random() < cfg.shock_probability:
            shock_amt = rng.uniform(cfg.shock_min, cfg.shock_max)
            rows.append(
                {
                    "date": d,
                    "amount": round(shock_amt, 2),
                    "category": "shock",
                    "type": "outflow",
                    "description": "Unplanned expense (equipment/repair/tax)",
                }
            )

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_transactions(csv_path: str) -> pd.DataFrame:
    """Load a real transaction CSV.

    Expected columns: date, amount, category, type (inflow/outflow).
    `amount` must be positive; sign is carried by `type`, matching the
    synthetic generator's schema so downstream code doesn't care which
    source it got.
    """
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    df["date"] = pd.to_datetime(df["date"])
    df["type"] = df["type"].str.lower().str.strip()
    invalid_types = set(df["type"]) - {"inflow", "outflow"}
    if invalid_types:
        raise ValueError(f"Unknown transaction type(s): {invalid_types}")
    if (df["amount"] < 0).any():
        raise ValueError("`amount` must be positive; use `type` to carry sign.")

    return df.sort_values("date").reset_index(drop=True)


def to_daily_net(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse a transaction ledger into one row per calendar day.

    Days with no transactions are filled with zero net flow so the
    resulting series has no gaps, which downstream lag/rolling features and
    time-series models both require.
    """
    return to_daily_flows(df)[["date", "net"]]


def to_daily_flows(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse a transaction ledger into one row per day with inflow,
    outflow, and net totals (all >= 0 except net, which carries sign).

    Kept separate from `net` because anomaly detection needs the raw
    outflow total (a big revenue day should never look like a spending
    spike), while forecasting only needs the net series.
    """
    inflow = np.where(df["type"] == "inflow", df["amount"], 0.0)
    outflow = np.where(df["type"] == "outflow", df["amount"], 0.0)
    daily = (
        pd.DataFrame({"date": df["date"], "inflow": inflow, "outflow": outflow})
        .groupby("date", as_index=False)[["inflow", "outflow"]]
        .sum()
    )
    full_range = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    daily = (
        daily.set_index("date")
        .reindex(full_range, fill_value=0.0)
        .rename_axis("date")
        .reset_index()
    )
    daily["net"] = daily["inflow"] - daily["outflow"]
    return daily


if __name__ == "__main__":
    txns = generate_transactions()
    txns.to_csv("data/synthetic_transactions.csv", index=False)
    print(f"Wrote {len(txns)} transactions to data/synthetic_transactions.csv")
