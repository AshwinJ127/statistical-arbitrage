"""
tests/test_signals.py

Tests for the signal generation and backtesting layer.
"""

import numpy as np
import pandas as pd
import pytest

from research.signals import (
    kalman_hedge_ratio,
    rolling_zscore,
    estimate_ou_params,
    break_even_z,
    SignalGenerator,
    run_pair,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_cointegrated_prices(
    n: int = 600,
    beta: float = 1.5,
    theta: float = 0.08,
    seed: int = 42,
) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    log_x = np.cumsum(rng.normal(0, 0.01, n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = spread[t - 1] * (1 - theta) + rng.normal(0, 0.005)
    # No intercept term — Kalman filter doesn't model an intercept,
    # so the test data must match the filter's observation equation.
    log_y = beta * log_x + spread
    idx = pd.date_range("2019-01-01", periods=n, freq="B")
    return pd.Series(np.exp(log_y), index=idx), pd.Series(np.exp(log_x), index=idx)


# ---------------------------------------------------------------------------
# Kalman filter
# ---------------------------------------------------------------------------

class TestKalmanHedgeRatio:
    def test_output_length_matches_input(self):
        y, x = make_cointegrated_prices()
        beta = kalman_hedge_ratio(np.log(y.values), np.log(x.values))
        assert len(beta) == len(y)

    def test_converges_to_true_beta(self):
        """After warmup, Kalman estimate should be close to the true β=1.5."""
        y, x = make_cointegrated_prices(n=1000, beta=1.5, theta=0.05)
        beta = kalman_hedge_ratio(np.log(y.values), np.log(x.values))
        # Check last 200 bars (post-warmup)
        mean_beta = beta[-200:].mean()
        assert abs(mean_beta - 1.5) < 0.3, f"Expected β≈1.5, got {mean_beta:.3f}"

    def test_adapts_to_regime_change(self):
        """Kalman should drift toward new beta after a regime shift."""
        rng = np.random.default_rng(1)
        log_x = np.cumsum(rng.normal(0, 0.01, 800))
        spread = np.zeros(800)
        for t in range(1, 800):
            spread[t] = spread[t-1] * 0.9 + rng.normal(0, 0.005)
        # No intercept so observation equation matches filter model.
        # First half: beta=1.0, second half: beta=2.0
        log_y = np.where(
            np.arange(800) < 400,
            1.0 * log_x + spread,
            2.0 * log_x + spread,
        )
        beta = kalman_hedge_ratio(log_y, log_x)
        early_beta = beta[100:300].mean()
        late_beta = beta[-100:].mean()
        # After regime change, late beta should be clearly higher than early beta
        assert late_beta > early_beta + 0.3, \
            f"Expected late β ({late_beta:.3f}) > early β ({early_beta:.3f}) + 0.3"


# ---------------------------------------------------------------------------
# Rolling z-score
# ---------------------------------------------------------------------------

class TestRollingZscore:
    def test_warmup_period_is_nan(self):
        s = pd.Series(np.random.randn(100))
        z = rolling_zscore(s, window=20)
        assert z.iloc[:19].isna().all()
        assert not z.iloc[20:].isna().any()

    def test_approximately_zero_mean_unit_variance(self):
        rng = np.random.default_rng(5)
        s = pd.Series(rng.normal(0, 1, 500))
        z = rolling_zscore(s, window=50).dropna()
        assert abs(z.mean()) < 0.2
        assert 0.8 < z.std() < 1.2

    def test_no_look_ahead(self):
        """Perturbing a future value must not change past z-scores."""
        s = pd.Series(np.random.randn(100))
        z1 = rolling_zscore(s, window=20).copy()
        s2 = s.copy()
        s2.iloc[80] += 100  # large shock in the future
        z2 = rolling_zscore(s2, window=20)
        # z-scores before the shock must be identical
        pd.testing.assert_series_equal(z1.iloc[:70], z2.iloc[:70])


# ---------------------------------------------------------------------------
# OU parameter estimation
# ---------------------------------------------------------------------------

class TestEstimateOuParams:
    def test_known_theta(self):
        """Estimated half-life should be in the right ballpark for θ=0.08."""
        y, x = make_cointegrated_prices(n=2000, theta=0.08)
        rng = np.random.default_rng(42)
        log_x = np.cumsum(rng.normal(0, 0.01, 2000))
        spread_arr = np.zeros(2000)
        for t in range(1, 2000):
            spread_arr[t] = spread_arr[t-1] * (1 - 0.08) + rng.normal(0, 0.005)
        params = estimate_ou_params(spread_arr)
        assert params["half_life"] is not np.inf
        # True half-life ≈ ln(2)/0.08 ≈ 8.7 days
        assert 3.0 < params["half_life"] < 20.0, f"Expected hl≈9, got {params['half_life']}"

    def test_random_walk_returns_large_halflife(self):
        """
        A random walk has AR(1) λ ≈ 0. Due to sampling noise, λ will be
        slightly negative rather than exactly 0, giving a large finite
        half-life. Checking > 20 days is a robust threshold.
        """
        rng = np.random.default_rng(99)
        rw = np.cumsum(rng.normal(0, 1, 500))
        params = estimate_ou_params(rw)
        assert params["half_life"] > 20 or params["half_life"] == np.inf

    def test_returns_dict_with_required_keys(self):
        spread = np.random.randn(100)
        params = estimate_ou_params(spread)
        assert {"theta", "mu", "sigma", "half_life", "lambda_"} == set(params.keys())


# ---------------------------------------------------------------------------
# Break-even z-score
# ---------------------------------------------------------------------------

class TestBreakEvenZ:
    def test_higher_cost_raises_threshold(self):
        bev_low = break_even_z(spread_std=0.02, beta=1.0, cost_bps=5)
        bev_high = break_even_z(spread_std=0.02, beta=1.0, cost_bps=20)
        assert bev_high > bev_low

    def test_higher_volatility_lowers_threshold(self):
        bev_low_vol = break_even_z(spread_std=0.01, beta=1.0, cost_bps=10)
        bev_high_vol = break_even_z(spread_std=0.05, beta=1.0, cost_bps=10)
        assert bev_high_vol < bev_low_vol

    def test_zero_std_returns_inf(self):
        bev = break_even_z(spread_std=0.0, beta=1.0)
        assert bev == np.inf


# ---------------------------------------------------------------------------
# SignalGenerator
# ---------------------------------------------------------------------------

class TestSignalGenerator:
    def test_generate_signals_returns_dataframe(self):
        y, x = make_cointegrated_prices()
        gen = SignalGenerator(y, x, use_kalman=True)
        sig = gen.generate_signals()
        assert isinstance(sig, pd.DataFrame)
        required = {"spread", "z_score", "beta", "signal", "position"}
        assert required.issubset(set(sig.columns))

    def test_position_is_lagged_signal(self):
        """Position at t must equal signal at t-1 (execution at next open)."""
        y, x = make_cointegrated_prices()
        gen = SignalGenerator(y, x, use_kalman=False, hedge_window=252)
        sig = gen.generate_signals().dropna()
        # position[t] == signal[t-1]
        pd.testing.assert_series_equal(
            sig["position"].iloc[1:].reset_index(drop=True),
            sig["signal"].iloc[:-1].reset_index(drop=True),
            check_names=False,
        )

    def test_no_simultaneous_long_short(self):
        """Position must be in {-1, 0, +1}."""
        y, x = make_cointegrated_prices()
        gen = SignalGenerator(y, x)
        sig = gen.generate_signals()
        assert sig["position"].isin([-1, 0, 1]).all()

    def test_backtest_has_required_columns(self):
        y, x = make_cointegrated_prices()
        gen = SignalGenerator(y, x)
        bt = gen.run_backtest()
        required = {"position", "spread", "z_score", "pnl", "cumulative_pnl"}
        assert required.issubset(set(bt.columns))

    def test_cumulative_pnl_is_cumsum_of_pnl(self):
        y, x = make_cointegrated_prices()
        gen = SignalGenerator(y, x)
        bt = gen.run_backtest()
        expected_cum = bt["pnl"].cumsum()
        pd.testing.assert_series_equal(bt["cumulative_pnl"], expected_cum, check_names=False)

    def test_summary_has_required_keys(self):
        y, x = make_cointegrated_prices()
        gen = SignalGenerator(y, x)
        gen.run_backtest()
        stats = gen.summary()
        required = {"sharpe", "sortino", "max_drawdown", "total_return",
                    "n_trades", "win_rate", "avg_holding_days"}
        assert required.issubset(set(stats.keys()))

    def test_strategy_profitable_on_clean_synthetic_data(self):
        """
        On strongly mean-reverting synthetic data the strategy should have
        positive total return after costs.
        """
        y, x = make_cointegrated_prices(n=1000, theta=0.15, seed=7)
        gen = SignalGenerator(y, x, entry_z=1.5, cost_bps=5, use_kalman=True)
        gen.run_backtest()
        stats = gen.summary()
        assert stats["total_return"] > 0, \
            f"Expected positive return on clean data, got {stats['total_return']}"

    def test_no_look_ahead_in_signals(self):
        """
        Perturbing future prices must not change signals before the shock.
        """
        y, x = make_cointegrated_prices(n=400)
        gen1 = SignalGenerator(y, x, zscore_window=40)
        sig1 = gen1.generate_signals().copy()

        # Inject a large shock in the future
        y2, x2 = y.copy(), x.copy()
        y2.iloc[300:] *= 2

        gen2 = SignalGenerator(y2, x2, zscore_window=40)
        sig2 = gen2.generate_signals()

        # Signals before the shock must be identical
        pd.testing.assert_series_equal(
            sig1["signal"].iloc[:250],
            sig2["signal"].iloc[:250],
        )


# ---------------------------------------------------------------------------
# Integration test: real stored data
# ---------------------------------------------------------------------------

import sqlite3
from data.pipeline import DB_PATH

def _db_has_data() -> bool:
    if not DB_PATH.exists():
        return False
    conn = sqlite3.connect(DB_PATH)
    n = conn.execute("SELECT COUNT(*) FROM ohlcv").fetchone()[0]
    conn.close()
    return n > 0


@pytest.mark.skipif(not _db_has_data(), reason="No data in DB")
def test_backtest_bac_pnc_real_data():
    """BAC/PNC should produce measurable signals on real data."""
    from data.pipeline import get_prices
    prices = get_prices(["BAC", "PNC"], "2018-01-01", "2023-12-31")
    bt, stats = run_pair("BAC", "PNC", prices, use_kalman=True)

    assert not bt.empty
    assert stats["n_trades"] > 5, "Expected at least 5 trades over 5 years"
    assert np.isfinite(stats["sharpe"]), "Sharpe must be finite"
    assert stats["max_drawdown"] <= 0, "Max drawdown must be non-positive"
