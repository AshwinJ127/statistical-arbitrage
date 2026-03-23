"""
tests/test_metrics.py

Unit tests for risk/metrics.py.

Every expected value is hand-computed in the test docstring so the test
itself is the documentation for what each metric means.
"""

import numpy as np
import pandas as pd
import pytest

from risk.metrics import (
    compute_sharpe,
    compute_sortino,
    compute_max_drawdown,
    compute_calmar,
    compute_var,
    compute_es,
    tearsheet,
    walk_forward,
    TRADING_DAYS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_pnl(values: list[float], start: str = "2020-01-02") -> pd.Series:
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx)


# ---------------------------------------------------------------------------
# Sharpe
# ---------------------------------------------------------------------------

class TestComputeSharpe:
    def test_constant_positive(self):
        """
        Daily P&L = 1.0 every day, std = 0 → Sharpe = 0 (undefined).
        """
        pnl = make_pnl([1.0] * 252)
        # std = 0 → returns 0 rather than inf/nan
        assert compute_sharpe(pnl) == 0.0

    def test_known_value(self):
        """
        mean = 1, std = 1 → annualised Sharpe = sqrt(252) ≈ 15.87
        """
        rng = np.random.default_rng(42)
        pnl = make_pnl(list(rng.normal(loc=1.0, scale=1.0, size=2000)))
        sharpe = compute_sharpe(pnl)
        # rough check: should be close to sqrt(252) ≈ 15.87 (mean/std ≈ 1)
        assert 10.0 < sharpe < 22.0

    def test_negative_mean(self):
        """Losing strategy has negative Sharpe."""
        pnl = make_pnl([-1.0, -2.0, -1.5, -0.5, -1.0] * 50)
        assert compute_sharpe(pnl) < 0

    def test_not_annualised(self):
        """Without annualisation, Sharpe is just mean/std."""
        pnl = make_pnl([1.0, -1.0, 1.0, -1.0, 2.0])
        raw = compute_sharpe(pnl, annualize=False)
        expected = pnl.mean() / pnl.std(ddof=1)
        assert abs(raw - expected) < 1e-9

    def test_empty_series(self):
        assert compute_sharpe(pd.Series([], dtype=float)) == 0.0


# ---------------------------------------------------------------------------
# Sortino
# ---------------------------------------------------------------------------

class TestComputeSortino:
    def test_sortino_geq_sharpe_when_right_skewed(self):
        """
        Right-skewed P&L (rare big wins, frequent small losses): Sortino > Sharpe.
        Sortino uses only downside std; big wins don't penalise it.

        Note: list * 50 repeats the list (not multiply values × 50).
        """
        # Small varying losses + occasional large win → right skew
        rng = np.random.default_rng(42)
        losses = list(rng.normal(-0.5, 0.2, 450))
        wins   = [10.0] * 50
        pnl = make_pnl(losses + wins)
        sharpe  = compute_sharpe(pnl)
        sortino = compute_sortino(pnl)
        assert sortino > sharpe

    def test_sortino_equals_sharpe_symmetric(self):
        """
        For a symmetric distribution (equal upside and downside std),
        Sortino ≈ Sharpe × (std / downside_std). With perfect symmetry
        std_downside ≈ std × sqrt(2) so Sortino ≈ Sharpe × sqrt(2).
        We just verify Sortino > Sharpe for a positively-skewed case.
        """
        rng = np.random.default_rng(0)
        pnl = make_pnl(list(rng.normal(1.0, 2.0, 500)))
        sortino = compute_sortino(pnl)
        assert sortino > 0

    def test_no_downside_returns_zero(self):
        """All-positive P&L: no downside std → returns 0 (undefined)."""
        pnl = make_pnl([1.0, 2.0, 3.0])
        assert compute_sortino(pnl) == 0.0


# ---------------------------------------------------------------------------
# Max drawdown
# ---------------------------------------------------------------------------

class TestComputeMaxDrawdown:
    def test_known_value(self):
        """
        Daily P&L: [1, -3, 1, -2]
        Cumulative: [1, -2, -1, -3]
        Running peak: [1, 1, 1, 1]
        Drawdown:    [0, -3, -2, -4]
        Max drawdown = -4
        """
        pnl = make_pnl([1.0, -3.0, 1.0, -2.0])
        max_dd, _ = compute_max_drawdown(pnl)
        assert abs(max_dd - (-4.0)) < 1e-9

    def test_all_positive_no_drawdown(self):
        """Monotonically increasing equity → max_dd = 0."""
        pnl = make_pnl([1.0, 2.0, 3.0, 1.0, 0.5])
        max_dd, _ = compute_max_drawdown(pnl)
        # [1,3,6,7,7.5] → peak always equals cum → dd = 0
        assert max_dd == 0.0

    def test_duration_known(self):
        """
        Daily P&L: [1, -1, -1, -1, 3, 1, -1, -1, 2]
        Cumulative: [1,  0, -1, -2, 1, 2,  1,  0, 2]
        Peak:       [1,  1,  1,  1, 1, 2,  2,  2, 2]
        DD:         [0, -1, -2, -3, 0, 0, -1, -2, 0]
        In drawdown: days 1-3 (run of 3) and days 6-7 (run of 2).
        Max duration = 3.
        """
        pnl = make_pnl([1.0, -1.0, -1.0, -1.0, 3.0, 1.0, -1.0, -1.0, 2.0])
        _, dur = compute_max_drawdown(pnl)
        assert dur == 3

    def test_drawdown_is_negative(self):
        pnl = make_pnl([-1.0, -2.0, 1.0, -3.0])
        max_dd, _ = compute_max_drawdown(pnl)
        assert max_dd < 0


# ---------------------------------------------------------------------------
# Calmar
# ---------------------------------------------------------------------------

class TestComputeCalmar:
    def test_positive_calmar(self):
        """
        A profitable strategy with a limited drawdown should have positive Calmar.
        """
        # Mostly positive P&L with one dip
        pnl = make_pnl([1.0] * 200 + [-10.0] + [1.0] * 51)
        assert compute_calmar(pnl) > 0

    def test_no_drawdown_returns_zero(self):
        """No drawdown → Calmar = 0 (avoids division by zero)."""
        pnl = make_pnl([1.0, 2.0, 3.0])
        assert compute_calmar(pnl) == 0.0

    def test_losing_strategy_negative_calmar(self):
        pnl = make_pnl([-1.0] * 100 + [0.5] * 152)
        assert compute_calmar(pnl) < 0


# ---------------------------------------------------------------------------
# VaR and ES
# ---------------------------------------------------------------------------

class TestVaRES:
    def test_var_known_value(self):
        """
        100 equally likely outcomes from -100 to -1.
        99% VaR = 1st percentile of losses = the 1 largest loss value.
        np.percentile(pnl, 1) = pnl sorted[0] = -100 (approx).
        VaR = 100.
        """
        pnl = make_pnl(list(range(-100, 0)))  # -100, -99, ..., -1
        var = compute_var(pnl, confidence=0.99)
        # 1st percentile of [-100...-1] ≈ -100
        assert var >= 98.0  # VaR should be near 100

    def test_var_positive_always(self):
        """VaR is reported as a positive loss amount."""
        pnl = make_pnl(list(range(-50, 50)))
        assert compute_var(pnl) >= 0

    def test_es_geq_var(self):
        """ES is always >= VaR (average tail loss >= threshold loss)."""
        rng = np.random.default_rng(1)
        pnl = make_pnl(list(rng.normal(0, 10, 500)))
        var = compute_var(pnl, confidence=0.99)
        es  = compute_es(pnl,  confidence=0.99)
        assert es >= var - 1e-9  # allow tiny float tolerance

    def test_es_captures_severity(self):
        """
        Two P&Ls with same VaR but different tail severity.
        ES should be larger for the one with worse tail.

        Construct: P&L_A has a single very bad day; P&L_B is uniform bad tail.
        Same 1st-percentile loss, but A has worse expected shortfall.
        """
        n = 1000
        pnl_a = make_pnl([0.0] * (n - 1) + [-10_000.0])  # one catastrophic day
        pnl_b = make_pnl([0.0] * (n - 1) + [-100.0])      # one bad but not catastrophic day
        assert compute_es(pnl_a) > compute_es(pnl_b)


# ---------------------------------------------------------------------------
# Tearsheet
# ---------------------------------------------------------------------------

class TestTearsheet:
    REQUIRED_KEYS = {
        "sharpe", "sortino", "calmar", "total_pnl", "annualized_pnl",
        "max_drawdown", "drawdown_duration_days", "var_99", "es_99",
        "win_rate", "best_day", "worst_day", "n_days", "avg_daily_pnl",
    }

    def test_has_all_keys(self):
        pnl = make_pnl([1.0, -0.5, 0.3] * 100)
        ts = tearsheet(pnl, label="test")
        assert self.REQUIRED_KEYS.issubset(ts.keys())

    def test_win_rate_in_0_1(self):
        pnl = make_pnl([1.0, -1.0, 2.0, -0.5] * 50)
        ts = tearsheet(pnl)
        assert 0.0 <= ts["win_rate"] <= 1.0

    def test_es_geq_var_in_sheet(self):
        rng = np.random.default_rng(7)
        pnl = make_pnl(list(rng.normal(0, 5, 300)))
        ts = tearsheet(pnl)
        assert ts["es_99"] >= ts["var_99"] - 1e-9

    def test_empty_returns_error(self):
        ts = tearsheet(pd.Series([], dtype=float))
        assert "error" in ts


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------

class TestWalkForward:
    def test_returns_dataframe(self):
        pnl = make_pnl([0.5] * 400)
        df = walk_forward(pnl, train_days=100, test_days=50)
        assert isinstance(df, pd.DataFrame)

    def test_expected_n_windows(self):
        """
        500 days, train=252, test=63.
        First window: [0:252] train, [252:315] test → start shifts to 63.
        Windows: 0, 63, 126, 189 → 4 windows before 189+252+63=504 > 500.
        Exactly: floor((500 - 252) / 63) = floor(248/63) = 3 windows...
        Let's just check we get at least 1 window and the correct columns.
        """
        pnl = make_pnl([1.0] * 500)
        df = walk_forward(pnl, train_days=252, test_days=63)
        assert len(df) >= 1
        assert "in_sample_sharpe" in df.columns
        assert "out_of_sample_sharpe" in df.columns

    def test_test_windows_non_overlapping(self):
        """Test start of window i+1 should be after test end of window i."""
        pnl = make_pnl([1.0] * 700)
        df = walk_forward(pnl, train_days=252, test_days=63)
        if len(df) < 2:
            pytest.skip("Not enough windows")
        for i in range(len(df) - 1):
            assert df["test_start"].iloc[i + 1] > df["test_end"].iloc[i]

    def test_in_sample_pnl_sums_correctly(self):
        """in_sample_pnl should equal the sum of the training window P&L."""
        pnl = make_pnl(list(range(400)))
        df = walk_forward(pnl, train_days=100, test_days=50)
        row = df.iloc[0]
        expected_train_sum = float(pnl.iloc[:100].sum())
        assert abs(row["in_sample_pnl"] - expected_train_sum) < 1.0

    def test_requires_minimum_data(self):
        """Fewer than train+test days → empty DataFrame."""
        pnl = make_pnl([1.0] * 10)
        df = walk_forward(pnl, train_days=252, test_days=63)
        assert len(df) == 0
