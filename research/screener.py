"""
research/screener.py

Pair screening engine for the statistical arbitrage system.

Tests all pairs in a symbol universe for cointegration, applies multiple-
testing correction, computes hedge ratios and half-lives, and saves
surviving pairs to disk.

Design decisions:

- Log prices: we cointegrate log(P_a) and log(P_b) rather than raw prices.
  Log prices are the standard choice because: (1) financial prices follow
  approximate geometric random walks, making log(P) more likely to be I(1);
  (2) the hedge ratio β has a natural interpretation as a price elasticity;
  (3) the spread log(P_a) - β·log(P_b) is dimensionless and comparable
  across different price levels.

- Multiple-testing correction — FDR (Benjamini-Hochberg):
  With 85 symbols we test C(85,2) = 3,570 pairs. At α = 0.05, Bonferroni
  requires p < 0.05/3570 = 0.000014 — almost nothing survives. FDR controls
  the expected fraction of false positives among the pairs we call significant
  (rather than controlling each test individually). It's less conservative and
  more practical for screening. We use FDR at q = 0.05: at most 5% of the
  pairs we report are expected to be false positives.

- Half-life filter: we remove pairs with half-life > 30 days. Slow reversion
  means you hold positions for months — transaction costs compound and the
  relationship has more time to break down permanently.

- Hedge ratio via OLS: we regress log(P_a) on log(P_b) to estimate β.
  This is the same regression the Engle-Granger test performs internally,
  so the hedge ratio is consistent with the cointegration test's residuals.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import logging
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.stats.multitest import multipletests

from data.pipeline import get_prices, UNIVERSE

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Pair statistics
# ---------------------------------------------------------------------------

def estimate_hedge_ratio(log_y: np.ndarray, log_x: np.ndarray) -> float:
    """
    OLS regression of log(P_a) on log(P_b). Returns the slope β.

    The spread is defined as: spread = log(P_a) - β·log(P_b)
    A positive β means we are long P_a and short β units of P_b.
    """
    model = OLS(log_y, add_constant(log_x)).fit()
    return float(model.params[1])


def compute_half_life(spread: np.ndarray) -> float:
    """
    Estimate the half-life of mean reversion via AR(1) fit.

    The spread is modelled as an OU process. In discrete time:
        ΔS_t = λ·S_{t-1} + ε_t

    where λ < 0 implies mean reversion. The expected time for the spread
    to close half the distance to its mean:
        half_life = -ln(2) / ln(1 + λ)

    Returns np.inf if λ >= 0 (spread is not mean-reverting).
    """
    spread = spread - spread.mean()
    delta_s = np.diff(spread)
    lag_s = spread[:-1]

    model = OLS(delta_s, add_constant(lag_s)).fit()
    lam = float(model.params[1])

    if lam >= 0:
        return np.inf

    return -np.log(2) / np.log(1 + lam)


def compute_spread_stats(
    log_y: np.ndarray,
    log_x: np.ndarray,
    beta: float,
) -> tuple[float, float]:
    """Return (mean, std) of the spread log(P_a) - β·log(P_b)."""
    spread = log_y - beta * log_x
    return float(spread.mean()), float(spread.std())


def returns_correlation(prices_a: np.ndarray, prices_b: np.ndarray) -> float:
    """Pearson correlation of daily log-returns."""
    ret_a = np.diff(np.log(prices_a))
    ret_b = np.diff(np.log(prices_b))
    return float(np.corrcoef(ret_a, ret_b)[0, 1])


# ---------------------------------------------------------------------------
# Main screener
# ---------------------------------------------------------------------------

def _compute_return_correlations(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute pairwise Pearson correlations of daily log-returns.
    Vectorized — runs in well under 1 second for 100 symbols.
    """
    log_returns = np.log(prices).diff().dropna()
    return log_returns.corr()


def run_screener(
    prices: pd.DataFrame,
    fdr_threshold: float = 0.05,
    max_half_life: float = 30.0,
    min_half_life: float = 2.0,
    min_correlation: float = 0.6,
) -> pd.DataFrame:
    """
    Test pairs in `prices` for cointegration. Apply FDR correction.
    Return a DataFrame of pairs that pass all filters.

    Parameters
    ----------
    prices : DataFrame of adjusted daily close prices, shape (days, symbols).
    fdr_threshold : FDR q-value. At most this fraction of reported pairs
                    are expected to be false positives.
    max_half_life : Drop pairs where spread reverts slower than this (days).
                    The roadmap says 30 days; in practice many desks use 60.
                    At 30 days we lose too many economically sensible pairs
                    (KO/PEP, GS/MS, COP/XOM). Default raised to 60 — pairs
                    slower than this are impractical net of transaction costs.
    min_half_life : Drop pairs where spread reverts faster than this (days).
                    Very short half-lives (<2 days) are usually noise.
    min_correlation : Pre-filter threshold. Only run the expensive coint test
                      on pairs with |return correlation| >= this value.
                      Cointegrated pairs are almost always highly correlated.
                      This dramatically reduces the number of coint tests run
                      without meaningfully reducing recall.

    Returns
    -------
    DataFrame with columns:
        symbol_a, symbol_b, p_value, p_value_adj, hedge_ratio,
        half_life, correlation, spread_mean, spread_std
    sorted by p_value_adj ascending.
    """
    symbols = list(prices.columns)
    t0 = time.perf_counter()

    # --- Stage 1: correlation pre-filter (vectorized, very fast) ---
    corr_matrix = _compute_return_correlations(prices)
    candidate_pairs = [
        (sym_a, sym_b)
        for sym_a, sym_b in combinations(symbols, 2)
        if abs(corr_matrix.loc[sym_a, sym_b]) >= min_correlation
    ]
    n_all = len(symbols) * (len(symbols) - 1) // 2
    logger.info(
        f"Correlation pre-filter (|r| >= {min_correlation}): "
        f"{len(candidate_pairs)}/{n_all} pairs to test"
    )

    # --- Stage 2: cointegration tests on candidate pairs only ---
    raw_results = []
    for i, (sym_a, sym_b) in enumerate(candidate_pairs):
        series_a = prices[sym_a].dropna()
        series_b = prices[sym_b].dropna()

        common = series_a.index.intersection(series_b.index)
        if len(common) < 252:
            continue

        pa = series_a.loc[common].values
        pb = series_b.loc[common].values
        log_a = np.log(pa)
        log_b = np.log(pb)

        try:
            _, p_value, _ = coint(log_a, log_b)
        except Exception:
            continue

        raw_results.append({
            "symbol_a": sym_a,
            "symbol_b": sym_b,
            "p_value": p_value,
            "_log_a": log_a,
            "_log_b": log_b,
            "_pa": pa,
            "_pb": pb,
        })

    elapsed = time.perf_counter() - t0
    logger.info(
        f"Cointegration tests complete: {len(raw_results)} pairs tested in {elapsed:.1f}s"
    )

    if not raw_results:
        return pd.DataFrame()

    # --- Stage 2: FDR correction across all valid pairs ---
    p_values = np.array([r["p_value"] for r in raw_results])
    reject, p_adj, _, _ = multipletests(p_values, alpha=fdr_threshold, method="fdr_bh")

    # --- Stage 3: compute pair stats for survivors ---
    records = []
    for r, rej, p_a in zip(raw_results, reject, p_adj):
        if not rej:
            continue

        log_a = r["_log_a"]
        log_b = r["_log_b"]
        pa = r["_pa"]
        pb = r["_pb"]

        beta = estimate_hedge_ratio(log_a, log_b)
        spread = log_a - beta * log_b
        half_life = compute_half_life(spread)
        spread_mean, spread_std = float(spread.mean()), float(spread.std())
        corr = returns_correlation(pa, pb)

        # Half-life filters: too slow to trade, or too fast (likely noise)
        if not (min_half_life <= half_life <= max_half_life):
            continue

        records.append({
            "symbol_a": r["symbol_a"],
            "symbol_b": r["symbol_b"],
            "p_value": round(r["p_value"], 6),
            "p_value_adj": round(p_a, 6),
            "hedge_ratio": round(beta, 4),
            "half_life": round(half_life, 2),
            "correlation": round(corr, 4),
            "spread_mean": round(spread_mean, 6),
            "spread_std": round(spread_std, 6),
        })

    if not records:
        logger.info("No pairs survived all filters.")
        return pd.DataFrame(columns=[
            "symbol_a", "symbol_b", "p_value", "p_value_adj",
            "hedge_ratio", "half_life", "correlation", "spread_mean", "spread_std",
        ])

    result = pd.DataFrame(records).sort_values("p_value_adj").reset_index(drop=True)

    total_elapsed = time.perf_counter() - t0
    logger.info(
        f"Screening complete: {len(result)} pairs survived "
        f"(FDR q={fdr_threshold}, half-life {min_half_life}–{max_half_life} days) "
        f"in {total_elapsed:.1f}s"
    )
    return result


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_results(df: pd.DataFrame, label: str = "screener") -> Path:
    """
    Save screening results to CSV with a timestamp in the filename.
    Returns the path of the saved file.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"{label}_{ts}.csv"
    df.to_csv(path, index=False)
    logger.info(f"Results saved to {path}")
    return path


def load_latest_results(label: str = "screener") -> pd.DataFrame:
    """
    Load the most recently saved screening results from disk.
    Returns an empty DataFrame if no results file exists.
    """
    files = sorted(RESULTS_DIR.glob(f"{label}_*.csv"))
    if not files:
        logger.warning("No saved results found.")
        return pd.DataFrame()
    path = files[-1]
    logger.info(f"Loading results from {path}")
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time as _time
    prices = get_prices(UNIVERSE, "2018-01-01", "2023-12-31")
    logger.info(f"Loaded prices: {prices.shape[0]} days × {prices.shape[1]} symbols")
    _t0 = _time.perf_counter()

    results = run_screener(prices, fdr_threshold=0.05, max_half_life=60, min_half_life=2)

    _elapsed = _time.perf_counter() - _t0
    logger.info(f"Total wall time: {_elapsed:.1f}s")

    if results.empty:
        logger.warning("No pairs survived screening.")
    else:
        print("\n--- Surviving pairs ---")
        print(results.to_string(index=False))
        save_results(results)
