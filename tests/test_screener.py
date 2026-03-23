"""
tests/test_screener.py

Tests for the pair screening engine.

Unit tests use synthetic cointegrated/non-cointegrated data — no DB required.
Integration test uses stored prices and is skipped if no data is available.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.screener import (
    estimate_hedge_ratio,
    compute_half_life,
    returns_correlation,
    run_screener,
    save_results,
    load_latest_results,
    RESULTS_DIR,
)
from data.pipeline import DB_PATH


# ---------------------------------------------------------------------------
# Synthetic data generators
# ---------------------------------------------------------------------------

def make_cointegrated_pair(
    n: int = 500,
    beta: float = 1.5,
    theta: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate two price series cointegrated in log space with known beta.

    log(X) follows a random walk (I(1)).
    log(Y) = 0.5 + beta * log(X) + spread, where spread is OU (I(0)).

    OLS of log(Y) on log(X) should recover beta.
    """
    rng = np.random.default_rng(seed)
    log_x = np.cumsum(rng.normal(0, 0.01, n))  # I(1) in log space

    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = spread[t-1] * (1 - theta) + rng.normal(0, 0.005)

    log_y = 0.5 + beta * log_x + spread
    return np.exp(log_y), np.exp(log_x)


def make_non_cointegrated_pair(n: int = 500, seed: int = 99) -> tuple[np.ndarray, np.ndarray]:
    """Two independent geometric random walks — no cointegration."""
    rng = np.random.default_rng(seed)
    x = np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    y = np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return y, x


def make_prices_df(pairs: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Wrap synthetic price arrays into a prices DataFrame."""
    idx = pd.date_range("2018-01-01", periods=len(pairs[0][0]), freq="B")
    data = {}
    for i, (y, x) in enumerate(pairs):
        data[f"A{i}"] = y
        data[f"B{i}"] = x
    return pd.DataFrame(data, index=idx)


# ---------------------------------------------------------------------------
# Unit tests: estimate_hedge_ratio
# ---------------------------------------------------------------------------

class TestEstimateHedgeRatio:
    def test_recovers_known_beta(self):
        """OLS should recover the true β within reasonable tolerance."""
        y, x = make_cointegrated_pair(n=1000, beta=1.5)
        beta_hat = estimate_hedge_ratio(np.log(y), np.log(x))
        assert abs(beta_hat - 1.5) < 0.15, f"Expected β≈1.5, got {beta_hat:.4f}"

    def test_beta_is_scalar(self):
        y, x = make_cointegrated_pair()
        beta = estimate_hedge_ratio(np.log(y), np.log(x))
        assert isinstance(beta, float)

    def test_beta_positive_for_positively_related_series(self):
        y, x = make_cointegrated_pair(beta=2.0)
        beta = estimate_hedge_ratio(np.log(y), np.log(x))
        assert beta > 0


# ---------------------------------------------------------------------------
# Unit tests: compute_half_life
# ---------------------------------------------------------------------------

class TestComputeHalfLife:
    def test_fast_mean_reversion(self):
        """θ=0.3 → half-life ≈ 2.0 days. Should be in a reasonable range."""
        y, x = make_cointegrated_pair(n=2000, beta=1.5, theta=0.3)
        beta = estimate_hedge_ratio(np.log(y), np.log(x))
        spread = np.log(y) - beta * np.log(x)
        hl = compute_half_life(spread)
        assert 1.0 < hl < 6.0, f"Expected half-life ~2 days, got {hl:.2f}"

    def test_slow_mean_reversion(self):
        """θ=0.05 → half-life ≈ 14 days."""
        y, x = make_cointegrated_pair(n=2000, beta=1.5, theta=0.05)
        beta = estimate_hedge_ratio(np.log(y), np.log(x))
        spread = np.log(y) - beta * np.log(x)
        hl = compute_half_life(spread)
        assert 5.0 < hl < 30.0, f"Expected half-life ~14 days, got {hl:.2f}"

    def test_non_mean_reverting_returns_large_value(self):
        """
        A pure random walk spread has λ ≈ 0 in AR(1), so half-life is very large.
        Due to sampling noise λ may be slightly negative (giving large finite hl)
        or zero/positive (giving inf). Either is correct.
        """
        rng = np.random.default_rng(7)
        spread = np.cumsum(rng.normal(0, 1, 500))  # random walk
        hl = compute_half_life(spread)
        assert hl == np.inf or hl > 100


# ---------------------------------------------------------------------------
# Unit tests: returns_correlation
# ---------------------------------------------------------------------------

class TestReturnsCorrelation:
    def test_identical_series_correlation_is_one(self):
        y, _ = make_cointegrated_pair()
        corr = returns_correlation(y, y)
        assert abs(corr - 1.0) < 1e-10

    def test_cointegrated_pair_positive_correlation(self):
        y, x = make_cointegrated_pair(beta=1.5)
        corr = returns_correlation(y, x)
        assert corr > 0.3

    def test_returns_float_in_range(self):
        y, x = make_non_cointegrated_pair()
        corr = returns_correlation(y, x)
        assert -1.0 <= corr <= 1.0


# ---------------------------------------------------------------------------
# Unit tests: run_screener
# ---------------------------------------------------------------------------

class TestRunScreener:
    def test_finds_cointegrated_pair(self):
        """Screener should find the synthetic cointegrated pair."""
        y, x = make_cointegrated_pair(n=600, beta=1.5, theta=0.15)
        prices = make_prices_df([(y, x)])
        results = run_screener(prices, fdr_threshold=0.10, max_half_life=30)
        # With strong cointegration and clean data, we expect to find it
        assert len(results) > 0

    def test_surviving_pairs_have_required_columns(self):
        y, x = make_cointegrated_pair(n=600, beta=1.5, theta=0.15)
        prices = make_prices_df([(y, x)])
        results = run_screener(prices, fdr_threshold=0.10, max_half_life=30)
        if results.empty:
            pytest.skip("No pairs survived — increase data length or loosen threshold")
        required = {"symbol_a", "symbol_b", "p_value", "p_value_adj",
                    "hedge_ratio", "half_life", "correlation",
                    "spread_mean", "spread_std"}
        assert required.issubset(set(results.columns))

    def test_half_life_filter_respected(self):
        """All returned pairs must have half_life within [min, max]."""
        y, x = make_cointegrated_pair(n=600, beta=1.5, theta=0.15)
        prices = make_prices_df([(y, x)])
        results = run_screener(prices, fdr_threshold=0.10, max_half_life=20, min_half_life=2)
        if results.empty:
            pytest.skip("No pairs survived")
        assert (results["half_life"] <= 20).all()
        assert (results["half_life"] >= 2).all()

    def test_returns_empty_for_non_cointegrated_data(self):
        """Two independent random walks should not survive at strict threshold."""
        pairs = [(make_non_cointegrated_pair(seed=s)) for s in range(10)]
        prices = make_prices_df(pairs)
        results = run_screener(prices, fdr_threshold=0.01, max_half_life=30)
        # Returns a valid (possibly empty) DataFrame — never crashes
        assert isinstance(results, pd.DataFrame)
        # May occasionally get a false positive at 1% — check it's very few
        assert len(results) <= 3

    def test_results_sorted_by_adjusted_pvalue(self):
        y, x = make_cointegrated_pair(n=600, beta=1.5, theta=0.15)
        prices = make_prices_df([(y, x)])
        results = run_screener(prices, fdr_threshold=0.10, max_half_life=30)
        if len(results) < 2:
            pytest.skip("Need at least 2 pairs to check sort order")
        assert results["p_value_adj"].is_monotonic_increasing


# ---------------------------------------------------------------------------
# Unit tests: save / load
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_save_and_load_roundtrip(self, tmp_path, monkeypatch):
        monkeypatch.setattr("research.screener.RESULTS_DIR", tmp_path)
        df = pd.DataFrame({
            "symbol_a": ["AAPL"], "symbol_b": ["MSFT"],
            "p_value": [0.01], "p_value_adj": [0.03],
            "hedge_ratio": [1.2], "half_life": [8.5],
            "correlation": [0.75], "spread_mean": [0.0], "spread_std": [0.02],
        })
        path = save_results(df, label="test")
        assert path.exists()

        # Reload from the tmp directory
        import research.screener as sc
        monkeypatch.setattr(sc, "RESULTS_DIR", tmp_path)
        loaded = load_latest_results(label="test")
        assert len(loaded) == 1
        assert loaded.iloc[0]["symbol_a"] == "AAPL"


# ---------------------------------------------------------------------------
# Integration test: real stored data
# ---------------------------------------------------------------------------

def _db_has_data() -> bool:
    if not DB_PATH.exists():
        return False
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute("SELECT COUNT(*) FROM ohlcv")
    n = cur.fetchone()[0]
    conn.close()
    return n > 0


@pytest.mark.skipif(not _db_has_data(), reason="No data in DB — run download_universe() first")
def test_screener_on_real_data():
    """
    Run the screener on a subset of real stored prices.
    Validates: runs without error, returns correct columns,
    all metrics are finite, processes fast enough.
    """
    from data.pipeline import get_prices, UNIVERSE
    import time

    sample = UNIVERSE[:20]  # 20 symbols → 190 pairs, fast
    prices = get_prices(sample, "2018-01-01", "2023-12-31")
    assert not prices.empty

    t0 = time.perf_counter()
    results = run_screener(prices, fdr_threshold=0.05, max_half_life=30)
    elapsed = time.perf_counter() - t0

    # Performance: 20 symbols in well under 60 seconds
    assert elapsed < 30, f"Screener took {elapsed:.1f}s on 20 symbols"

    if results.empty:
        return  # valid outcome — no pairs survived strict filters

    required = {"symbol_a", "symbol_b", "p_value", "p_value_adj",
                "hedge_ratio", "half_life", "correlation"}
    assert required.issubset(set(results.columns))

    # All metrics must be finite
    for col in ["p_value", "p_value_adj", "hedge_ratio", "half_life", "correlation"]:
        assert results[col].apply(np.isfinite).all(), f"{col} has non-finite values"

    # p-values must be in [0, 1]
    assert (results["p_value"] >= 0).all() and (results["p_value"] <= 1).all()
    assert (results["p_value_adj"] >= 0).all() and (results["p_value_adj"] <= 1).all()

    # half-life within requested bounds
    assert (results["half_life"] >= 2).all()
    assert (results["half_life"] <= 30).all()
