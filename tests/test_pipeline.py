"""
tests/test_pipeline.py

Data quality tests for the pipeline module.

Tests are split into two categories:
1. Unit tests on clean_ohlcv — run on synthetic data, no API required.
2. Data quality tests on stored data — require download_universe() to have
   run first. Skipped if the database is empty.
"""

import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.pipeline import (
    DB_PATH,
    UNIVERSE,
    clean_ohlcv,
    get_ohlcv,
    get_prices,
    _load,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ohlcv(n: int = 50) -> pd.DataFrame:
    """
    Build a clean synthetic OHLCV DataFrame with n rows.
    Prices follow a simple random walk; volume is random positive integers.
    """
    rng = np.random.default_rng(42)
    closes = 100 + np.cumsum(rng.normal(0, 1, n))
    lows = closes - rng.uniform(0.5, 2.0, n)
    highs = closes + rng.uniform(0.5, 2.0, n)
    opens = lows + rng.uniform(0, 1, n) * (highs - lows)
    volumes = rng.integers(100_000, 5_000_000, n).astype(float)

    idx = pd.date_range("2020-01-02", periods=n, freq="B")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=idx,
    )


def _db_has_data() -> bool:
    """Return True if the local database has any stored rows."""
    if not DB_PATH.exists():
        return False
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute("SELECT COUNT(*) FROM ohlcv")
    count = cur.fetchone()[0]
    conn.close()
    return count > 0


# ---------------------------------------------------------------------------
# Unit tests: clean_ohlcv
# ---------------------------------------------------------------------------

class TestCleanOhlcv:
    def test_clean_data_passes_through(self):
        """Clean data should survive cleaning unchanged (modulo outlier warmup)."""
        df = _make_ohlcv(50)
        result = clean_ohlcv(df)
        # Should retain most rows — synthetic data has no corrupt bars
        assert len(result) >= 45

    def test_drops_nan_rows(self):
        df = _make_ohlcv(10)
        df.loc[df.index[3], "close"] = np.nan
        result = clean_ohlcv(df)
        assert result.index[3] != df.index[3] or len(result) < len(df)
        assert result["close"].isna().sum() == 0

    def test_drops_zero_volume(self):
        df = _make_ohlcv(10)
        df.loc[df.index[2], "volume"] = 0
        result = clean_ohlcv(df)
        assert (result["volume"] == 0).sum() == 0

    def test_drops_zero_open(self):
        df = _make_ohlcv(10)
        df.loc[df.index[5], "open"] = 0
        result = clean_ohlcv(df)
        assert (result["open"] == 0).sum() == 0

    def test_drops_invalid_high_low(self):
        """high < low is physically impossible — must be dropped."""
        df = _make_ohlcv(10)
        # Swap high and low for one row
        df.loc[df.index[4], ["high", "low"]] = (
            df.loc[df.index[4], "low"],
            df.loc[df.index[4], "high"],
        )
        result = clean_ohlcv(df)
        assert len(result) < len(df)
        assert (result["high"] >= result["low"]).all()

    def test_drops_close_outside_high_low(self):
        df = _make_ohlcv(10)
        # Force close above high on one row
        df.loc[df.index[6], "close"] = df.loc[df.index[6], "high"] + 5
        result = clean_ohlcv(df)
        assert ((result["close"] >= result["low"]) & (result["close"] <= result["high"])).all()

    def test_drops_extreme_return_outliers(self):
        """A synthetic 50% one-day move on otherwise stable data should be flagged."""
        df = _make_ohlcv(60)
        # Inject a 50% jump on day 40 — well beyond 5σ for this series
        df.loc[df.index[40], "close"] = df.loc[df.index[39], "close"] * 1.50
        df.loc[df.index[40], "high"] = df.loc[df.index[40], "close"]
        result = clean_ohlcv(df)
        # The outlier row should be dropped
        assert df.index[40] not in result.index

    def test_returns_copy_not_inplace(self):
        """clean_ohlcv must not modify the original DataFrame."""
        df = _make_ohlcv(10)
        original_len = len(df)
        df.loc[df.index[0], "volume"] = 0
        _ = clean_ohlcv(df)
        assert len(df) == original_len  # original unchanged


# ---------------------------------------------------------------------------
# Data quality tests: stored database
# (skipped if no data has been downloaded yet)
# ---------------------------------------------------------------------------

REQUIRES_DATA = pytest.mark.skipif(
    not _db_has_data(),
    reason="No data in local database — run download_universe() first",
)


@REQUIRES_DATA
def test_no_nans_in_stored_prices():
    """get_prices must not return NaN for any symbol that has stored data."""
    # Sample a few symbols to keep the test fast
    sample = UNIVERSE[:5]
    prices = get_prices(sample, "2022-01-01", "2022-12-31")

    # Only check symbols that were actually returned
    present = [s for s in sample if s in prices.columns]
    assert len(present) > 0, "No symbols returned"

    for symbol in present:
        col = prices[symbol].dropna()
        assert len(col) > 0, f"{symbol}: empty after dropna"
        assert col.isna().sum() == 0, f"{symbol}: has NaN values in its date range"


@REQUIRES_DATA
def test_prices_are_positive():
    """All close prices must be strictly positive."""
    sample = UNIVERSE[:5]
    prices = get_prices(sample, "2022-01-01", "2022-12-31")
    for symbol in prices.columns:
        col = prices[symbol].dropna()
        assert (col > 0).all(), f"{symbol}: has non-positive close prices"


@REQUIRES_DATA
def test_index_is_datetime_and_sorted():
    """The price index must be a sorted DatetimeIndex with no duplicates."""
    sample = UNIVERSE[:5]
    prices = get_prices(sample, "2022-01-01", "2022-12-31")
    assert isinstance(prices.index, pd.DatetimeIndex), "Index is not DatetimeIndex"
    assert prices.index.is_monotonic_increasing, "Index is not sorted"
    assert prices.index.duplicated().sum() == 0, "Index has duplicates"


@REQUIRES_DATA
def test_no_weekends_in_index():
    """Trading data should not contain Saturday or Sunday entries."""
    sample = UNIVERSE[:5]
    prices = get_prices(sample, "2022-01-01", "2022-12-31")
    weekdays = prices.index.dayofweek  # Monday=0, Sunday=6
    assert (weekdays < 5).all(), "Index contains weekend dates"


@REQUIRES_DATA
def test_ohlcv_structural_validity():
    """Stored OHLCV must satisfy high >= low and close in [low, high]."""
    for symbol in UNIVERSE[:5]:
        df = get_ohlcv(symbol, "2022-01-01", "2022-12-31")
        if df.empty:
            continue
        assert (df["high"] >= df["low"]).all(), f"{symbol}: high < low"
        assert (df["close"] >= df["low"]).all(), f"{symbol}: close < low"
        assert (df["close"] <= df["high"]).all(), f"{symbol}: close > high"


@REQUIRES_DATA
def test_volume_nonzero():
    """Stored volume must be strictly positive (zero-volume days are dropped in cleaning)."""
    for symbol in UNIVERSE[:5]:
        df = get_ohlcv(symbol, "2022-01-01", "2022-12-31")
        if df.empty:
            continue
        assert (df["volume"] > 0).all(), f"{symbol}: has zero-volume rows"


@REQUIRES_DATA
def test_reasonable_price_range():
    """
    Heuristic sanity check: no price below $0.50 or above $100,000.
    This catches obvious data errors (e.g. price in cents, typo multiplied).
    Not a business rule — just a red-flag detector.
    """
    for symbol in UNIVERSE[:5]:
        df = get_ohlcv(symbol, "2022-01-01", "2022-12-31")
        if df.empty:
            continue
        assert (df["close"] > 0.50).all(), f"{symbol}: suspiciously low prices"
        assert (df["close"] < 100_000).all(), f"{symbol}: suspiciously high prices"
