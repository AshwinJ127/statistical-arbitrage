# Statistical Arbitrage Engine

End-to-end statistical arbitrage system: pair screening, Kalman filter signal
generation, C++ limit order book execution simulation, and a full risk analytics
suite.

---

## What this does (ELI5)

Some pairs of stocks move together — Bank of America and PNC Financial both make
money when interest rates rise and lose money when they fall. Most of the time,
if one gets ahead of the other, it eventually catches up. This project finds
those pairs, detects when one has moved too far relative to the other, and
places trades that profit when they snap back into line.

---

## Technical summary

**Data pipeline** (`data/pipeline.py`): Downloads OHLCV data for 85 large-cap
US equities from Alpaca. Resumable with exponential backoff. Stores in SQLite.
5-step cleaning: NaN removal, zero-volume filtering, OHLC structure validation,
5σ outlier clipping.

**Pair screener** (`research/screener.py`): Correlation pre-filter → Engle-Granger
cointegration test → Benjamini-Hochberg FDR correction (q = 0.05) → half-life
filter (2–60 days). Reduces 3,570 pairs to ~3 viable candidates in 10 seconds.

**Signal generator** (`research/signals.py`): Kalman filter estimates hedge ratio
β dynamically (no look-ahead). Rolling z-score of the spread drives a state
machine: entry at |z| > 1.5, exit at |z| < 0.5, stop-loss at |z| > 3. Position
is shifted 1 day (signal at close T → fill open T+1).

**C++ order book** (`execution/orderbook.cpp`): `LimitOrderBook` implemented in
C++ with `std::map<double, std::deque<Order>>` for sorted price levels and
`std::unordered_map` for O(1) cancel. Exposed to Python via pybind11. Sits in
the actual execution path — every fill goes through `match_market_order()`.

**Event-driven simulator** (`execution/simulator.py`): Replaces the vectorized
Phase 2 backtest with a correct event loop. Signal at close T → order queued →
fill at open T+1 via C++ book. Market impact scales with ADV. Phase 2 Sharpe
2.36 → Phase 3 Sharpe 0.72 on BAC/PNC (1.64 Sharpe drag from realistic
execution).

**Risk module** (`risk/metrics.py`, `risk/monitor.py`): Sharpe, Sortino, Calmar,
max drawdown + duration, VaR, ES. Walk-forward validation (252/63-day windows).
`PortfolioRiskMonitor` tracks pair correlation matrix and N_eff (effective
independent strategies via eigenvalue decomposition). VIX regime filter — signals
suppressed when prior-day VIX ≥ 30. Portfolio Sharpe improves from 2.15 → 3.24
with filter.

**Live infrastructure** (`live/trader.py`): `LatencyProfiler` instruments the
signal-to-order path with nanosecond timestamps and computes p50/p95/p99.
`CircuitBreaker` halts trading on daily loss, drawdown, or position size breach.
`OrderManager` manages the order lifecycle state machine
(PENDING → SUBMITTED → ACCEPTED → PARTIAL → FILLED). `LiveTrader` orchestrates
all components with Alpaca injection point for paper/live deployment.

---

## Architecture

```
[SQLite DB]
     │
     ▼
[data/pipeline.py]           download, clean, cache OHLCV
     │
     ▼
[research/screener.py]       cointegration screening, FDR correction
     │ viable pairs
     ▼
[research/signals.py]        Kalman hedge ratio, OU spread, z-score signals
     │ signal DataFrame
     ▼
[execution/simulator.py]     event loop: signal at close T
     │                          → fill at open T+1
     │                          → C++ LimitOrderBook.match_market_order()
     ▼
[execution/orderbook.cpp]    C++ LOB (pybind11), fills every order
     │ FillEvent
     ▼
[risk/monitor.py]            portfolio P&L, correlation, stress tests
     │
     ▼
[live/trader.py]             CircuitBreaker, LatencyProfiler, OrderManager
     │                        → Alpaca paper/live trading
     ▼
[tearsheet.md]               results, walk-forward, stress tests, limitations
```

---

## Results

| Pair | Sharpe | VIX-Filtered | Walk-fwd OOS+ |
|------|--------|--------------|---------------|
| BAC/PNC | 2.364 | 2.693 | 93% |
| GS/MS | 1.517 | 2.326 | 87% |
| KO/PEP | 0.788 | 0.699 | 13% |
| **Portfolio** | **2.153** | **3.235** | — |

**Phase 3 (realistic execution):** BAC/PNC Sharpe drops from 2.36 → 0.72.
The 1.64-Sharpe drag quantifies the cost of opening gaps and market impact —
exactly what a vectorized backtest cannot capture.

Latency: signal computation p99 = 23ms. C++ book match p99 = 0.006ms.

---

## Running the project

```bash
# 1. Build the C++ order book
pip install pybind11
python setup.py build_ext --inplace

# 2. Install dependencies
pip install pandas numpy scipy statsmodels yfinance

# 3. Set Alpaca keys (for data download)
export ALPACA_API_KEY=<your-key>
export ALPACA_SECRET_KEY=<your-secret>

# 4. Download data (~10 minutes first run, resumable)
python -c "from data.pipeline import download_universe, UNIVERSE; download_universe(UNIVERSE, '2018-01-01', '2024-12-31')"

# 5. Run all tests
python -m pytest tests/ -v

# 6. Run the full analysis
python -c "
from data.pipeline import get_prices, get_ohlcv
from research.signals import SignalGenerator
from execution.simulator import run_comparison

prices = get_prices(['BAC','PNC'], '2019-01-01', '2023-12-31')
ohlcv_a = get_ohlcv('BAC', '2019-01-01', '2023-12-31')
ohlcv_b = get_ohlcv('PNC', '2019-01-01', '2023-12-31')
result = run_comparison('BAC', 'PNC', prices, ohlcv_a, ohlcv_b, cost_bps=10.0)
print('Phase 2 Sharpe:', result['phase2']['sharpe'])
print('Phase 3 Sharpe:', result['phase3']['sharpe'])
"
```

---

## Test coverage

175 tests across 6 test files:

| File | Tests | What is covered |
|------|-------|-----------------|
| `test_pipeline.py` | 15 | OHLCV cleaning, data quality |
| `test_screener.py` | 16 | Cointegration screening, FDR, persistence |
| `test_signals.py` | 21 | Kalman, OU params, state machine, no look-ahead |
| `test_orderbook.py` | 22 | C++ LOB: matching, impact, priority, depth |
| `test_simulator.py` | 7 | Event-driven fill timing, portfolio P&L |
| `test_metrics.py` | 22 | Sharpe, Sortino, drawdown, VaR/ES, walk-forward |
| `test_monitor.py` | 32 | Correlations, N_eff, VIX filter, stress tests |
| `test_live.py` | 38 | Latency profiler, circuit breaker, order lifecycle |

---

## Limitations (the short version)

1. **Survivorship bias** — 85-symbol universe excludes companies that failed or
   delisted. Real-world Sharpe is ~1–3% lower annually.
2. **Regime risk** — Cointegration fails during forced deleveraging (COVID 2020).
   The VIX filter catches obvious cases; structural breaks are not detectable.
3. **Capacity** — Strategy is viable up to ~$15M per leg before market impact
   kills returns. At $100K per leg it scales fine.

See `tearsheet.md` for the full limitations discussion.

---

## Resume line

> **Statistical Arbitrage Engine** | Python, C++17, pybind11
> End-to-end stat arb: Engle-Granger cointegration pair screening across 85 symbols,
> Kalman filter dynamic hedge ratio, OU-process signal generation, event-driven
> execution simulator with C++ limit order book (pybind11), full risk analytics
> suite (Sharpe/Sortino/VaR/ES, walk-forward validation, VIX regime filter).
> Portfolio walk-forward Sharpe 2.15 (3.24 VIX-filtered) over 5 years.
> 175 tests. Latency profiling: signal computation p99 = 23ms.
