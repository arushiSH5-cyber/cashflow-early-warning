"""Cashflow Early Warning -- Streamlit dashboard.

Ties the whole pipeline together for a business owner: generate (or upload)
transactions, forecast the next stretch of daily net cash flow with either
model, project the running balance, and surface the runway, high-risk
weeks, and spending anomalies that actually call for action.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.alerts import build_alert_report
from src.data_gen import BusinessConfig, generate_transactions, load_transactions, to_daily_flows
from src.forecast import compare_models, forecast_future

st.set_page_config(page_title="Cashflow Early Warning", layout="wide")
st.title("Cashflow Early Warning")
st.caption(
    "Forecasts your cash runway and flags the future weeks where projected "
    "outflows would outrun inflows -- with enough lead time to act."
)


@st.cache_data(show_spinner="Simulating transactions...")
def _cached_generate(config_kwargs: dict) -> pd.DataFrame:
    return generate_transactions(BusinessConfig(**config_kwargs))


@st.cache_data(show_spinner="Forecasting...")
def _cached_forecast(daily_key: str, daily: pd.DataFrame, horizon: int, model: str) -> pd.DataFrame:
    return forecast_future(daily, horizon=horizon, model=model)


@st.cache_data(show_spinner="Backtesting both models (this compares historical accuracy)...")
def _cached_compare(daily_key: str, daily: pd.DataFrame, horizon: int, n_splits: int) -> dict:
    result = compare_models(daily, horizon=horizon, n_splits=n_splits, min_train_size=150)
    return {"sarima": result["sarima"], "lightgbm": result["lightgbm"]}


with st.sidebar:
    st.header("Data source")
    source = st.radio("Transactions", ["Synthetic (simulated)", "Upload CSV"], index=0)

    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "CSV with columns: date, amount, category, type", type="csv"
        )
        txns = load_transactions(uploaded) if uploaded else None
        starting_balance = st.number_input("Current cash balance ($)", value=40000.0, step=1000.0)
    else:
        st.subheader("Business shape")
        n_days = st.slider("Days of history to simulate", 180, 1095, 730, step=30)
        starting_balance = st.number_input("Starting balance ($)", value=40000.0, step=1000.0)
        monthly_rent = st.number_input("Monthly rent ($)", value=6500.0, step=500.0)
        biweekly_payroll = st.number_input("Biweekly payroll ($)", value=22000.0, step=1000.0)
        daily_revenue_base = st.number_input("Avg daily revenue ($)", value=1800.0, step=100.0)
        seed = st.number_input("Random seed", value=42, step=1)

        txns = _cached_generate(
            dict(
                n_days=n_days,
                starting_balance=starting_balance,
                monthly_rent=monthly_rent,
                biweekly_payroll=biweekly_payroll,
                daily_revenue_base=daily_revenue_base,
                seed=seed,
            )
        )

    st.header("Forecast settings")
    model_choice = st.selectbox("Model", ["lightgbm", "sarima"], index=0)
    horizon = st.slider("Forecast horizon (days)", 14, 120, 60, step=7)
    threshold = st.number_input("Crunch threshold ($ balance)", value=0.0, step=500.0)

if txns is None:
    st.info("Upload a transactions CSV to continue.")
    st.stop()

daily_flows = to_daily_flows(txns)
daily_net = daily_flows[["date", "net"]]
daily_key = f"{daily_flows['date'].min()}_{daily_flows['date'].max()}_{len(daily_flows)}_{daily_flows['net'].sum():.2f}"

forecast = _cached_forecast(daily_key, daily_net, horizon, model_choice)
report = build_alert_report(
    current_balance=starting_balance,
    forecast=forecast,
    daily_flows=daily_flows,
    threshold=threshold,
)
runway = report["runway"]

col1, col2, col3 = st.columns(3)
col1.metric("Current balance", f"${starting_balance:,.0f}")
if runway.crunch_date is not None:
    col2.metric(
        "Projected crunch date",
        runway.crunch_date.strftime("%b %d, %Y"),
        delta=f"{runway.lead_time_days} days lead time",
        delta_color="inverse",
    )
else:
    col2.metric("Projected crunch date", "None in forecast window", delta="Healthy", delta_color="normal")
col3.metric(
    "Worst-case crunch date",
    runway.crunch_date_worst_case.strftime("%b %d, %Y") if runway.crunch_date_worst_case is not None else "None",
)

# --- Forecast + runway chart ---
# `starting_balance` is the balance as of the LAST historical day, so the
# historical series is reconstructed backward from it: balance[i] = balance
# - (total remaining net after day i) = starting_balance - total_net + cumsum[i].
daily_net_with_balance = daily_net.copy()
daily_net_with_balance["balance"] = (
    starting_balance - daily_net["net"].sum() + daily_net["net"].cumsum()
)
hist_tail = daily_net_with_balance.tail(120)

fig = go.Figure()
fig.add_trace(
    go.Scatter(x=hist_tail["date"], y=hist_tail["balance"], name="Historical balance", line=dict(color="#4C78A8"))
)
fig.add_trace(
    go.Scatter(x=runway.balances["date"], y=runway.balances["balance"], name="Forecasted balance", line=dict(color="#F58518"))
)
fig.add_trace(
    go.Scatter(
        x=pd.concat([runway.balances["date"], runway.balances["date"][::-1]]),
        y=pd.concat([runway.balances["upper_balance"], runway.balances["lower_balance"][::-1]]),
        fill="toself",
        fillcolor="rgba(245,133,24,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Confidence band",
        showlegend=True,
    )
)
fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="Crunch threshold")
fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)

# --- High-risk weeks ---
st.subheader("High-risk weeks")
if len(report["high_risk_weeks"]):
    st.dataframe(
        report["high_risk_weeks"][["week_start", "min_balance", "min_lower_balance"]].style.format(
            {"min_balance": "${:,.0f}", "min_lower_balance": "${:,.0f}"}
        ),
        use_container_width=True,
    )
else:
    st.success("No weeks in the forecast window dip below the threshold, even in the worst case.")

# --- Anomalies ---
st.subheader("Unusual spending vs. baseline")
if len(report["anomalies"]):
    st.dataframe(
        report["anomalies"].style.format({"outflow": "${:,.0f}", "z_score": "{:.1f}"}),
        use_container_width=True,
    )
else:
    st.success("No unusual spending spikes detected.")

# --- Model comparison ---
st.subheader("Model comparison (walk-forward backtest)")
compare_horizon = min(14, horizon)
with st.spinner("Running backtest..."):
    metrics = _cached_compare(daily_key, daily_net, compare_horizon, 4)
comp_df = pd.DataFrame(
    {
        "Model": ["SARIMA", "LightGBM"],
        "MAE ($)": [metrics["sarima"]["mae"], metrics["lightgbm"]["mae"]],
        "MAPE (%)": [metrics["sarima"]["mape"], metrics["lightgbm"]["mape"]],
        "Folds": [metrics["sarima"]["n_folds"], metrics["lightgbm"]["n_folds"]],
    }
)
st.dataframe(comp_df.style.format({"MAE ($)": "${:,.0f}", "MAPE (%)": "{:.1f}"}), use_container_width=True)
