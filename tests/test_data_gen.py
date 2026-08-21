import numpy as np
import pandas as pd

from src.data_gen import BusinessConfig, generate_transactions, to_daily_flows, to_daily_net


def test_generate_transactions_shape_and_columns():
    cfg = BusinessConfig(n_days=90, seed=1)
    txns = generate_transactions(cfg)
    assert len(txns) > 0
    assert set(["date", "amount", "category", "type", "description"]).issubset(txns.columns)
    assert set(txns["type"].unique()).issubset({"inflow", "outflow"})
    assert (txns["amount"] >= 0).all()


def test_generate_transactions_is_reproducible_with_seed():
    cfg = BusinessConfig(n_days=60, seed=7)
    a = generate_transactions(cfg)
    b = generate_transactions(cfg)
    pd.testing.assert_frame_equal(a, b)


def test_generate_transactions_different_seed_differs():
    a = generate_transactions(BusinessConfig(n_days=60, seed=1))
    b = generate_transactions(BusinessConfig(n_days=60, seed=2))
    assert not a["amount"].equals(b["amount"])


def test_recurring_outflows_present():
    cfg = BusinessConfig(n_days=90, seed=1)
    txns = generate_transactions(cfg)
    categories = set(txns["category"].unique())
    assert "rent" in categories
    assert "payroll" in categories
    assert "revenue" in categories


def test_to_daily_net_has_no_gaps_and_matches_running_balance():
    cfg = BusinessConfig(n_days=120, seed=3, starting_balance=10000.0)
    txns = generate_transactions(cfg)
    daily = to_daily_net(txns)

    expected_days = (daily["date"].max() - daily["date"].min()).days + 1
    assert len(daily) == expected_days

    running_balance = cfg.starting_balance + daily["net"].cumsum()
    signed_total = np.where(txns["type"] == "inflow", txns["amount"], -txns["amount"]).sum()
    assert np.isclose(running_balance.iloc[-1] - cfg.starting_balance, signed_total)


def test_to_daily_flows_net_equals_inflow_minus_outflow():
    txns = generate_transactions(BusinessConfig(n_days=90, seed=5))
    flows = to_daily_flows(txns)
    assert np.allclose(flows["net"], flows["inflow"] - flows["outflow"])
    assert (flows["inflow"] >= 0).all()
    assert (flows["outflow"] >= 0).all()
