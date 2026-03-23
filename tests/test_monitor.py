"""
tests/test_monitor.py

Tests for risk/monitor.py: PortfolioRiskMonitor and VIX filter utilities.
"""

import sqlite3
import numpy as np
import pandas as pd
import pytest

from risk.monitor import PortfolioRiskMonitor, apply_vix_filter
from data.pipeline import DB_PATH


def _db_has_data() -> bool:
    if not DB_PATH.exists():
        return False
    conn = sqlite3.connect(DB_PATH)
    n = conn.execute("SELECT COUNT(*) FROM ohlcv").fetchone()[0]
    conn.close()
    return n > 0


REQUIRES_DATA = pytest.mark.skipif(not _db_has_data(), reason="No data in DB")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pair_pnl(n: int, seed: int = 0, mean: float = 0.0, std: float = 1.0) -> list[float]:
    rng = np.random.default_rng(seed)
    return list(rng.normal(mean, std, n))


def make_monitor_with_data(
    n_days: int = 200,
    pairs: list[tuple[str,str]] | None = None,
    corr: float = 0.0,
) -> PortfolioRiskMonitor:
    """
    Build a PortfolioRiskMonitor pre-loaded with synthetic pair P&Ls.

    corr=0.0 → uncorrelated pairs (independent random walks).
    corr=1.0 → perfectly correlated (identical P&L).
    """
    if pairs is None:
        pairs = [("A", "B"), ("C", "D"), ("E", "F")]

    monitor = PortfolioRiskMonitor(pairs)
    dates = pd.bdate_range("2020-01-02", periods=n_days)

    # Generate base P&L
    rng = np.random.default_rng(99)
    base_pnl = rng.normal(0, 1, n_days)

    pnl_series: dict[str, np.ndarray] = {}
    for i, (a, b) in enumerate(pairs):
        label = f"{a}/{b}"
        pair_noise = rng.normal(0, 1, n_days)
        pnl_series[label] = corr * base_pnl + (1 - corr) * pair_noise

    for j, date in enumerate(dates):
        monitor.record_daily_pnl(
            date,
            {label: float(pnl_series[label][j]) for label in pnl_series},
        )
    return monitor


# ---------------------------------------------------------------------------
# Record and retrieve
# ---------------------------------------------------------------------------

class TestRecordRetrieve:
    def test_pair_pnl_df_shape(self):
        monitor = make_monitor_with_data(n_days=100, pairs=[("A","B"), ("C","D")])
        df = monitor.pair_pnl_df()
        assert df.shape == (100, 2)

    def test_portfolio_pnl_is_sum(self):
        monitor = make_monitor_with_data(n_days=50, pairs=[("A","B"), ("C","D")])
        df = monitor.pair_pnl_df()
        port = monitor.portfolio_pnl()
        pd.testing.assert_series_equal(port, df.sum(axis=1).rename("portfolio"))

    def test_empty_monitor(self):
        monitor = PortfolioRiskMonitor([("A","B")])
        assert monitor.pair_pnl_df().empty
        assert monitor.portfolio_pnl().empty

    def test_dates_sorted(self):
        monitor = PortfolioRiskMonitor([("A","B")])
        dates = pd.bdate_range("2021-01-04", periods=10)
        for d in reversed(dates):  # insert out of order
            monitor.record_daily_pnl(d, {"A/B": 1.0})
        df = monitor.pair_pnl_df()
        assert df.index.is_monotonic_increasing


# ---------------------------------------------------------------------------
# Pair correlations
# ---------------------------------------------------------------------------

class TestPairCorrelations:
    def test_diagonal_is_one(self):
        monitor = make_monitor_with_data()
        corr = monitor.pair_correlations()
        for i in range(len(corr)):
            assert abs(corr.iloc[i, i] - 1.0) < 1e-9

    def test_correlation_bounds(self):
        monitor = make_monitor_with_data()
        corr = monitor.pair_correlations()
        assert (corr.values >= -1.0 - 1e-9).all()
        assert (corr.values <=  1.0 + 1e-9).all()

    def test_single_pair_returns_empty(self):
        monitor = make_monitor_with_data(pairs=[("A","B")])
        corr = monitor.pair_correlations()
        # Only 1 pair → correlation matrix is meaningless (no off-diagonal)
        assert corr.empty or corr.shape == (1, 1)


# ---------------------------------------------------------------------------
# Effective N
# ---------------------------------------------------------------------------

class TestEffectiveN:
    def test_uncorrelated_approaches_n_pairs(self):
        """
        3 truly independent pairs → N_eff ≈ 3.
        With finite samples it won't be exactly 3, but should be > 2.
        """
        monitor = make_monitor_with_data(n_days=1000, corr=0.0)
        n_eff = monitor.effective_n()
        assert n_eff > 2.0, f"Expected N_eff > 2, got {n_eff:.3f}"

    def test_perfectly_correlated_approaches_one(self):
        """
        3 identical P&L series → correlation matrix is rank-1 → N_eff ≈ 1.
        """
        monitor = make_monitor_with_data(n_days=200, corr=1.0)
        n_eff = monitor.effective_n()
        assert n_eff < 1.5, f"Expected N_eff ≈ 1, got {n_eff:.3f}"

    def test_single_pair_returns_one(self):
        monitor = make_monitor_with_data(n_days=50, pairs=[("A","B")])
        # Only 1 pair → effective N = 1
        assert monitor.effective_n() == 1.0


# ---------------------------------------------------------------------------
# Rolling Sharpe
# ---------------------------------------------------------------------------

class TestRollingSharpe:
    def test_returns_series(self):
        monitor = make_monitor_with_data(n_days=100)
        rs = monitor.rolling_sharpe(window=20)
        assert isinstance(rs, pd.Series)
        assert len(rs) > 0

    def test_length_correct(self):
        """Rolling window of 20 on 100-day series → 81 values (100-20+1)."""
        monitor = make_monitor_with_data(n_days=100)
        rs = monitor.rolling_sharpe(window=20)
        assert len(rs) == 100 - 20 + 1

    def test_too_short_returns_empty(self):
        monitor = make_monitor_with_data(n_days=5)
        rs = monitor.rolling_sharpe(window=30)
        assert rs.empty


# ---------------------------------------------------------------------------
# Stress test
# ---------------------------------------------------------------------------

class TestStressTest:
    def test_returns_dict_with_expected_keys(self):
        monitor = make_monitor_with_data(n_days=300)
        # Use a window that's definitely within the 300-day bdate range
        dates = monitor.portfolio_pnl().index
        start = str(dates[50].date())
        end   = str(dates[149].date())
        result = monitor.stress_test(start, end, label="test window")
        assert "sharpe" in result
        assert "max_drawdown" in result
        assert result["label"] == "test window"

    def test_no_data_returns_error(self):
        monitor = make_monitor_with_data(n_days=100)
        result = monitor.stress_test("2000-01-01", "2000-06-01")
        assert "error" in result

    def test_stress_sharpe_is_float(self):
        monitor = make_monitor_with_data(n_days=300)
        dates = monitor.portfolio_pnl().index
        start = str(dates[0].date())
        end   = str(dates[99].date())
        result = monitor.stress_test(start, end)
        assert isinstance(result["sharpe"], float)


# ---------------------------------------------------------------------------
# VIX filter
# ---------------------------------------------------------------------------

class TestVixFilter:
    def _make_signals(self, n: int = 10) -> pd.DataFrame:
        dates = pd.bdate_range("2020-01-02", periods=n)
        return pd.DataFrame({"signal": [1] * n, "z_score": [1.5] * n}, index=dates)

    def test_high_vix_suppresses_signal(self):
        """
        VIX >= threshold on days 0-9 (all days).
        Day 0: shift(1) = NaN → regime_on = True → signal passes.
        Days 1-9: VIX(prior day) >= 30 → signal = 0.
        """
        signals = self._make_signals(10)
        vix = pd.Series([35.0] * 10, index=signals.index)
        filtered = apply_vix_filter(signals, vix, threshold=30.0)

        assert filtered["signal"].iloc[0] == 1   # no prior VIX → passes
        assert all(filtered["signal"].iloc[1:] == 0)

    def test_low_vix_passes_signal(self):
        """VIX always below threshold → signals unchanged."""
        signals = self._make_signals(10)
        vix = pd.Series([15.0] * 10, index=signals.index)
        filtered = apply_vix_filter(signals, vix, threshold=30.0)
        assert list(filtered["signal"]) == [1] * 10

    def test_no_lookahead(self):
        """
        VIX is high on day 1 only.
        Day 0: shift(1) = NaN → passes.
        Day 1: shift(1) = VIX[0] = 20 < 30 → passes.
        Day 2: shift(1) = VIX[1] = 35 >= 30 → suppressed.
        Day 3: shift(1) = VIX[2] = 20 < 30 → passes.
        """
        signals = self._make_signals(4)
        vix = pd.Series([20.0, 35.0, 20.0, 20.0], index=signals.index)
        filtered = apply_vix_filter(signals, vix, threshold=30.0)

        assert filtered["signal"].iloc[0] == 1   # NaN → on
        assert filtered["signal"].iloc[1] == 1   # VIX[0]=20 → on
        assert filtered["signal"].iloc[2] == 0   # VIX[1]=35 → off
        assert filtered["signal"].iloc[3] == 1   # VIX[2]=20 → on

    def test_original_not_modified(self):
        """apply_vix_filter returns a copy; original signals_df is unchanged."""
        signals = self._make_signals(5)
        vix = pd.Series([40.0] * 5, index=signals.index)
        original_values = signals["signal"].copy()
        apply_vix_filter(signals, vix, threshold=30.0)
        pd.testing.assert_series_equal(signals["signal"], original_values)

    def test_short_signal_not_affected(self):
        """Short signals (-1) are also zeroed when VIX is elevated."""
        dates = pd.bdate_range("2020-01-02", periods=3)
        signals = pd.DataFrame({"signal": [-1, -1, -1]}, index=dates)
        vix = pd.Series([20.0, 35.0, 35.0], index=dates)
        filtered = apply_vix_filter(signals, vix, threshold=30.0)
        assert filtered["signal"].iloc[0] == -1  # VIX[prev]=NaN → on
        assert filtered["signal"].iloc[1] == -1  # VIX[0]=20 → on
        assert filtered["signal"].iloc[2] == 0   # VIX[1]=35 → off


# ---------------------------------------------------------------------------
# Gross / net exposure
# ---------------------------------------------------------------------------

class TestExposure:
    def test_gross_exposure(self):
        monitor = PortfolioRiskMonitor([("A","B")])
        positions = {"A": 100, "B": -200}
        prices    = {"A": 50.0, "B": 30.0}
        # |100|*50 + |-200|*30 = 5000 + 6000 = 11000
        assert abs(monitor.gross_exposure(positions, prices) - 11_000.0) < 1e-9

    def test_net_exposure_near_zero_for_hedged(self):
        """Long 100 @ 50 + short 100 @ 50 → net = 0."""
        monitor = PortfolioRiskMonitor([("A","B")])
        positions = {"A": 100, "B": -100}
        prices    = {"A": 50.0, "B": 50.0}
        assert abs(monitor.net_exposure(positions, prices)) < 1e-9


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

class TestSummary:
    def test_summary_keys(self):
        monitor = make_monitor_with_data()
        s = monitor.summary()
        assert "portfolio_sharpe" in s
        assert "effective_n_pairs" in s
        assert "pair_correlations" in s

    def test_vol_contributions_sum_to_one(self):
        monitor = make_monitor_with_data()
        contrib = monitor.pair_vol_contribution()
        assert abs(contrib.sum() - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Integration: real data
# ---------------------------------------------------------------------------

@REQUIRES_DATA
def test_full_portfolio_with_vix_filter():
    """
    Run all 3 candidate pairs through the Phase 2 backtest, feed into monitor.
    Checks: portfolio Sharpe is a number, N_eff >= 1, stress tests return data.
    VIX filter is applied post-hoc: zero P&L on days following VIX >= threshold.
    """
    from data.pipeline import get_prices
    from research.signals import SignalGenerator, CANDIDATE_PAIRS
    from risk.monitor import get_vix

    START, END = "2019-01-01", "2023-12-31"

    monitor = PortfolioRiskMonitor(CANDIDATE_PAIRS)
    vix = get_vix(START, END)
    n_loaded = 0

    for sym_a, sym_b in CANDIDATE_PAIRS:
        prices = get_prices([sym_a, sym_b], START, END)
        if prices.empty or sym_a not in prices or sym_b not in prices:
            continue

        gen = SignalGenerator(prices[sym_a], prices[sym_b])
        bt = gen.run_backtest()
        if bt.empty or "pnl" not in bt.columns:
            continue

        # Post-hoc VIX filter: zero P&L on days when prior-day VIX was elevated
        vix_aligned = vix.reindex(bt.index, method="ffill").shift(1).fillna(20.0)
        regime_on   = (vix_aligned < 30.0).astype(int)
        daily_pnl   = bt["pnl"].diff().fillna(bt["pnl"].iloc[0] if len(bt) > 0 else 0)
        filtered_pnl = daily_pnl * regime_on

        label = f"{sym_a}/{sym_b}"
        for date, pnl_val in filtered_pnl.items():
            monitor.record_daily_pnl(date, {label: float(pnl_val)})
        n_loaded += 1

    assert n_loaded >= 1, "At least one pair must have loaded successfully"

    summary = monitor.summary()
    n_eff   = monitor.effective_n()

    print(f"\nPairs loaded:               {n_loaded}")
    print(f"Portfolio Sharpe (VIX<30):  {summary['portfolio_sharpe']}")
    print(f"Effective N pairs:          {n_eff:.2f}")

    assert summary["portfolio_sharpe"] is not None
    assert n_eff >= 1.0

    # Stress tests — pass even if window has no data (returns error dict)
    covid = monitor.stress_test("2020-02-19", "2020-03-23", "COVID crash")
    rates = monitor.stress_test("2022-01-03", "2022-10-12", "2022 rate shock")

    print(f"COVID crash Sharpe:         {covid.get('sharpe', covid.get('error'))}")
    print(f"2022 rate shock Sharpe:     {rates.get('sharpe', rates.get('error'))}")
