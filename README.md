# cashflow-early-warning

Most small businesses that fail don't fail from a lack of profit — they fail
from cash-flow *timing*. Payroll, rent, and suppliers all get paid before
the corresponding revenue lands, and a business that's profitable on paper
can still run out of cash in the gap. This project forecasts a business's
daily cash position, projects it forward into a **runway**, and flags the
specific future weeks where projected outflows would outrun inflows — with
enough lead time for an owner to actually do something about it.

It runs end-to-end with **zero external data** (a configurable synthetic
transaction simulator stands in for a real business), and also accepts a
real CSV of transactions.

## What it does

1. **Simulates** (or loads) a small business's daily transaction ledger:
   recurring outflows (payroll, rent, suppliers), irregular seasonal
   revenue, and occasional expense shocks.
2. **Forecasts** daily net cash flow with two different approaches —
   SARIMA and LightGBM — and backtests both with a walk-forward
   (time-ordered) split, never a shuffled one.
3. **Projects a runway**: current balance + forecast = a running balance
   curve, with the first date it dips below a threshold flagged as the
   projected crunch date, and a second, earlier "worst-case" date computed
   from the lower confidence band.
4. **Flags anomalies**: spending days that don't fit the business's own
   recurring weekly or monthly rhythm.
5. **Shows it all** in a Streamlit dashboard.

## Project structure

```
src/
  data_gen.py   synthetic transaction simulator + real-CSV loader
  features.py   lag / rolling-window / calendar features (leakage-safe)
  forecast.py   SARIMA + LightGBM, walk-forward backtest, MAE/MAPE
  alerts.py     runway calc, crunch-week detection, anomaly flags
app.py          Streamlit dashboard
tests/          pytest suite, incl. a walk-forward leakage test
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the tests:

```bash
pytest
```

Launch the dashboard:

```bash
streamlit run app.py
```

Generate a standalone CSV of synthetic transactions:

```bash
python -m src.data_gen
```

To use real data instead of the simulator, upload a CSV in the dashboard's
sidebar (or call `src.data_gen.load_transactions("your_file.csv")`
directly) with columns: `date, amount, category, type` — `amount` is
always positive; `type` is `inflow` or `outflow`.

## Why two forecasting models

- **SARIMA** (`statsmodels`): a classical time-series model over the daily
  net-cash-flow series alone, using its own autocorrelation and weekly
  seasonality. Cheap, and a legitimate baseline for a signal that's mostly
  "the same weekly pattern plus drift."
- **LightGBM**: a gradient-boosting regressor over engineered lag/rolling/
  calendar features (`src/features.py`), forecasting recursively (each
  day's prediction feeds the next day's lag features, since real future
  values obviously aren't available at forecast time).

We chose **SARIMA over Prophet** for the classical baseline. Prophet's
backend (`cmdstanpy`) needs a compiled Stan toolchain fetched at install
time, which isn't guaranteed to succeed in an offline or restricted
environment — a hard requirement here was that the whole repo runs with
zero external dependencies beyond `pip install`. SARIMA via `statsmodels`
has no such install risk and is just as legitimate a classical baseline for
a business's weekly-seasonal cash flow.

### Walk-forward backtesting (no shuffling)

Both models are evaluated with a **walk-forward** backtest
(`forecast.walk_forward_backtest`): for each fold, the model trains only on
rows strictly *before* a cutoff date and is evaluated on the following
`horizon` days, with the cutoff advancing forward through the series across
folds. There is no k-fold, no shuffling, no random split — a forecaster
that predicted the future using data from *after* the date it's being
tested on would look better than it actually is. This is asserted directly
in `tests/test_forecast.py`
(`test_walk_forward_backtest_never_trains_on_future_data`): every fold's
`train_end_date` is strictly less than its `test_start_date`.

### Model comparison

Backtest on the default synthetic business (`n_days=730`, `horizon=14`,
4 walk-forward folds, `min_train_size=150`):

| Model    | MAE ($) | MAPE (%) | Folds |
|----------|--------:|---------:|------:|
| SARIMA   |   2,998 |    112.3 |     4 |
| LightGBM |   4,985 |    175.9 |     4 |

(MAPE is computed with the error denominator floored at $100 — see
`forecast.mape`'s docstring — since daily *net* cash flow crosses zero
constantly, which makes a raw percentage error blow up on days where the
true value happens to be near zero.)

**SARIMA won here, and it's not a fluke of this particular business.** The
synthetic series has a strong, clean weekly seasonal shape (payroll always
lands on the same weekday, revenue follows a repeating weekday multiplier),
which is exactly what SARIMA's seasonal term is built to model directly.
LightGBM, by contrast, forecasts this horizon *recursively*: each day's
prediction becomes an input feature for the next day's prediction, so
small errors compound over the 14-day horizon instead of staying anchored
to the series' seasonal structure. LightGBM's per-fold MAE is also more
volatile (3,519–6,075 vs. SARIMA's tighter 2,163–3,762), consistent with
that compounding effect. LightGBM would be expected to close the gap (or
win outright) on a business with more irregular, feature-driven
patterns — e.g. where cash flow depends on interactions a linear
seasonal model can't express — but for a mostly-periodic small-business
cash flow, the simpler classical model is the better fit.

## Runway and alerting logic (`src/alerts.py`)

- `compute_runway`: projects the running balance forward from the current
  balance using the forecast, and reports two crunch dates — the point
  estimate's first breach, and an earlier "worst case" from the lower
  confidence band, since an owner should plan around the pessimistic case,
  not just the central forecast.
- `flag_high_risk_weeks`: groups the projection into weeks and flags any
  week where the *lower-band* balance dips below the threshold.
- `detect_anomalies`: flags outflow days that don't match the business's
  own recurring pattern. It scores each day against both a same-weekday
  baseline (catches payroll/supplier-style weekly recurrence) and a
  same-day-of-month baseline (catches rent-style monthly recurrence,
  which lands on a different weekday every time), and only flags a day if
  neither baseline explains it. See the docstring in `alerts.py` for why a
  single weekday-only baseline was tried first and rejected — it flagged
  ordinary monthly rent payments as "anomalies" every time rent happened
  to fall on a weekday it hadn't seen rent on before.

**Known limitation:** anomaly detection needs a few occurrences of a given
weekday/day-of-month to establish a baseline, so the first month or two of
a new dataset can produce a false positive or two while it "learns" the
business's rhythm (analogous to `min_train_size` in the backtest). It also
won't reliably catch a shock that happens to land on the same day as an
already-large, highly variable recurring payment (e.g. a shock hidden
inside a payroll run) — a real limitation of a generic detector with no
transaction-category information, not a bug.

## Tests

```bash
pytest -v
```

29 tests covering: the data generator (reproducibility, no gaps, balance
consistency), feature engineering (every lag/rolling feature verified to
use only prior rows), forecasting (shape/sanity checks for both models,
and the walk-forward no-leakage guarantee), and alerting (runway/crunch
detection and anomaly flagging against constructed scenarios with known
answers).
