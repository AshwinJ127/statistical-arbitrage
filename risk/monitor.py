"""
risk/monitor.py

Portfolio risk monitor for the statistical arbitrage engine.

PortfolioRiskMonitor tracks multi-pair P&L over time and provides:
  - Pair correlation matrix + effective number of independent strategies
  - Rolling Sharpe of the aggregate portfolio
  - Gross/net exposure from live positions
  - Stress test results for user-specified crisis windows
  - Regime filter: VIX-based signal suppression

The VIX filter is the most important addition over Phase 3. On the BAC/PNC
pair, Phase 3 Sharpe was 0.72 over 2019–2023, which included two brutal
regimes: COVID (Feb–Mar 2020) and the 2022 rate shock. Suppressing signals
when VIX > 30 avoids the periods where cointegration assumptions break down
(everyone is deleveraging, correlations spike, pairs diverge without reverting).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import yfinance as yf
from collections import defaultdict

from risk.metrics import tearsheet, compute_sharpe


# ---------------------------------------------------------------------------
# VIX utilities
# ---------------------------------------------------------------------------

def get_vix(start: str, end: str) -> pd.Series:
    """
    Download VIX closing prices from yfinance.

    VIX (CBOE Volatility Index) measures 30-day implied volatility on the
    S&P 500. It spikes during crises: COVID hit 82, 2022 rate shock peaked
    at ~38, 2008 GFC peaked at 80. Historically, VIX > 30 corresponds to
    periods where stat-arb spreads stop reverting and widen uncontrollably.
    """
    raw = yf.download("^VIX", start=start, end=end, progress=False)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.squeeze()
    close.index = pd.to_datetime(close.index)
    return close.sort_index()


def apply_vix_filter(
    signals_df: pd.DataFrame,
    vix: pd.Series,
    threshold: float = 30.0,
) -> pd.DataFrame:
    """
    Suppress signals on days following a VIX close above threshold.

    No look-ahead: we use the *prior* day's VIX close. If VIX closed
    above threshold on day T, signals on day T+1 are zeroed. On day T
    itself, we couldn't have known VIX's closing level before we generated
    the signal, so we don't filter day T (we filter the *next* execution day).

    The practical flow:
        signal at close T → suppressed if VIX(T) >= threshold
        fill at open T+1 → (order never sent)

    If VIX data is unavailable for a given date (holiday, gap), we forward-
    fill from the last available value and default to regime=ON (no suppression)
    for dates before any VIX data.
    """
    filtered = signals_df.copy()
    # Align VIX to signal index, forward-fill gaps (holidays/weekends)
    vix_aligned = vix.reindex(signals_df.index, method="ffill")
    # Shift 1: signal on day T filtered by VIX on day T (use yesterday's close)
    # NaN before first VIX data → regime=on (no suppression)
    # shift(1): use *prior* day's VIX so we don't look ahead
    # NaN on the first row (no prior VIX) → fillna(True) = regime on
    regime_on = (vix_aligned < threshold).shift(1).infer_objects(copy=False).fillna(True)
    filtered["signal"] = (filtered["signal"] * regime_on.astype(int)).astype(int)
    return filtered


# ---------------------------------------------------------------------------
# Portfolio risk monitor
# ---------------------------------------------------------------------------

class PortfolioRiskMonitor:
    """
    Tracks multi-pair portfolio risk.

    Usage:
        monitor = PortfolioRiskMonitor([("BAC","PNC"), ("GS","MS"), ("KO","PEP")])

        # After running each pair's backtest:
        for date, row in backtest_result.iterrows():
            monitor.record_daily_pnl(date, {"BAC/PNC": row["daily_pnl"]})

        print(monitor.summary())
        print(monitor.stress_test("2020-02-19", "2020-03-23", label="COVID"))
    """

    def __init__(self, pairs: list[tuple[str, str]]):
        self.pairs = pairs
        # pair_label → list of (date, daily_pnl) tuples
        self._records: dict[str, list] = defaultdict(list)

    @staticmethod
    def pair_label(sym_a: str, sym_b: str) -> str:
        return f"{sym_a}/{sym_b}"

    def record_daily_pnl(
        self,
        date: pd.Timestamp,
        pair_pnls: dict[str, float],
    ) -> None:
        """
        Record one day of P&L for each active pair.
        pair_pnls keys must be 'A/B' label strings.
        """
        for label, pnl in pair_pnls.items():
            self._records[label].append((date, float(pnl)))

    def pair_pnl_df(self) -> pd.DataFrame:
        """
        Build a DataFrame of daily P&L per pair, aligned on a DatetimeIndex.
        Columns = pair labels, rows = trading days.
        Missing days are filled with 0 (pair was flat that day).
        """
        dfs = {}
        for label, recs in self._records.items():
            if recs:
                dates, pnls = zip(*recs)
                dfs[label] = pd.Series(
                    list(pnls), index=pd.DatetimeIndex(dates), name=label
                )
        if not dfs:
            return pd.DataFrame()
        df = pd.DataFrame(dfs).sort_index().fillna(0.0)
        return df

    def portfolio_pnl(self) -> pd.Series:
        """Aggregate portfolio daily P&L = sum of all pair P&Ls."""
        df = self.pair_pnl_df()
        if df.empty:
            return pd.Series(dtype=float)
        s = df.sum(axis=1)
        s.name = "portfolio"
        return s

    def pair_correlations(self) -> pd.DataFrame:
        """Pairwise Pearson correlation matrix of daily pair P&Ls."""
        df = self.pair_pnl_df()
        if df.empty or df.shape[1] < 2:
            return pd.DataFrame()
        return df.corr()

    def effective_n(self) -> float:
        """
        Effective number of independent strategies from eigenvalue decomposition.

            N_eff = (Σλᵢ)² / Σλᵢ²

        Interpretation:
          N_eff ≈ N_pairs  → pairs are uncorrelated, full diversification benefit
          N_eff ≈ 1        → pairs are perfectly correlated, no diversification

        This uses the correlation matrix eigenvalues (not covariance) so the
        result is scale-invariant. Eigenvalues of a positive semi-definite
        matrix are non-negative; small negatives from numerical noise are clipped.
        """
        corr = self.pair_correlations()
        if corr.empty or len(corr) < 2:
            return float(len(self._records))
        eigvals = np.linalg.eigvalsh(corr.values)
        eigvals = np.maximum(eigvals, 0.0)  # clip numerical noise
        if eigvals.sum() == 0:
            return 1.0
        return float((eigvals.sum() ** 2) / (eigvals ** 2).sum())

    def rolling_sharpe(self, window: int = 30) -> pd.Series:
        """Rolling annualized Sharpe of the portfolio P&L."""
        port = self.portfolio_pnl()
        if len(port) < window:
            return pd.Series(dtype=float)
        roll_mean = port.rolling(window).mean()
        roll_std  = port.rolling(window).std(ddof=1)
        sharpe = (roll_mean / roll_std.replace(0, np.nan)) * np.sqrt(252)
        return sharpe.dropna()

    def stress_test(
        self,
        start: str,
        end: str,
        label: str = "",
    ) -> dict:
        """
        Full tearsheet for the portfolio P&L during a crisis window.

        Preset crisis windows:
          COVID crash: "2020-02-19" → "2020-03-23"  (S&P peak to trough)
          2022 rate shock: "2022-01-03" → "2022-10-12"  (start of hikes to trough)

        Returns the same dict as tearsheet(), restricted to the window.
        If no data was recorded for the window, returns an error dict.
        """
        port = self.portfolio_pnl()
        window = port.loc[start:end].dropna()
        if window.empty:
            return {"label": label or f"{start}–{end}", "error": "no data in window"}
        return tearsheet(window, label=label or f"{start}–{end}")

    def gross_exposure(
        self,
        positions: dict[str, int],
        prices: dict[str, float],
    ) -> float:
        """Sum of |position × price| across all symbols. Dollar gross exposure."""
        return sum(abs(qty) * prices.get(sym, 0.0) for sym, qty in positions.items())

    def net_exposure(
        self,
        positions: dict[str, int],
        prices: dict[str, float],
    ) -> float:
        """Signed sum of position × price. Near-zero = market-neutral."""
        return sum(qty * prices.get(sym, 0.0) for sym, qty in positions.items())

    def pair_vol_contribution(self) -> pd.Series:
        """
        Each pair's contribution to total portfolio volatility.

        Computed as the standard deviation of each pair's daily P&L, normalised
        so contributions sum to 1. Used to flag pairs that dominate portfolio risk.

        Note: this is marginal vol contribution, not component VaR. For a first-
        pass risk budget it's sufficient. A proper component VaR would use the
        full covariance matrix.
        """
        df = self.pair_pnl_df()
        if df.empty:
            return pd.Series(dtype=float)
        vols = df.std(ddof=1)
        total = vols.sum()
        return (vols / total) if total > 0 else vols

    def summary(self) -> dict:
        """
        Portfolio-level summary: Sharpe, effective N, volatility contributions.
        """
        port = self.portfolio_pnl()
        corr = self.pair_correlations()
        vol_contrib = self.pair_vol_contribution()

        return {
            "portfolio_sharpe":      round(compute_sharpe(port), 3) if len(port) > 2 else None,
            "n_pairs":               len(self._records),
            "effective_n_pairs":     round(self.effective_n(), 2),
            "pair_vol_contributions": vol_contrib.round(3).to_dict(),
            "pair_correlations":     corr.round(3).to_dict() if not corr.empty else {},
        }
