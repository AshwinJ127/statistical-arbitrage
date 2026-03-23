"""
risk/metrics.py

Performance metrics for the statistical arbitrage engine.

All functions accept a daily P&L series (dollar terms from Phase 3, or
log-spread units from Phase 2 — the ratios are scale-invariant). The
convention throughout is that larger positive values are better and
drawdown is reported as a negative number.

Design choices:
  - ddof=1 throughout (unbiased std estimate)
  - Annualization: ×√252 (calendar trading days)
  - VaR/ES: historical (non-parametric), no normality assumption
  - walk_forward: validation-only (parameters fixed), not optimization
    Sliding test windows are non-overlapping; training windows overlap.
    This tests edge consistency across time without in-sample parameter leakage.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------

def compute_sharpe(pnl: pd.Series, annualize: bool = True) -> float:
    """Annualized Sharpe ratio from a daily P&L series."""
    pnl = pnl.dropna()
    if len(pnl) < 2 or pnl.std(ddof=1) == 0:
        return 0.0
    s = pnl.mean() / pnl.std(ddof=1)
    return float(s * np.sqrt(TRADING_DAYS) if annualize else s)


def compute_sortino(pnl: pd.Series, annualize: bool = True) -> float:
    """
    Sortino ratio: uses only downside deviation in the denominator.

    Unlike Sharpe, upside volatility doesn't penalise the ratio.
    Better than Sharpe when return distributions are right-skewed (which
    a mean-reverting strategy's should be during good regimes).
    """
    pnl = pnl.dropna()
    downside = pnl[pnl < 0]
    if len(downside) < 2 or downside.std(ddof=1) == 0:
        return 0.0
    s = pnl.mean() / downside.std(ddof=1)
    return float(s * np.sqrt(TRADING_DAYS) if annualize else s)


def compute_max_drawdown(pnl: pd.Series) -> tuple[float, int]:
    """
    Maximum drawdown of a daily P&L series.

    Returns (max_drawdown, duration_days):
      max_drawdown  — largest peak-to-trough decline (negative number)
      duration_days — longest consecutive run of days below prior peak

    Uses cumulative sum of daily P&L as the equity curve. For dollar P&L
    this gives dollar drawdown; for log-spread P&L it gives spread-unit drawdown.
    """
    pnl = pnl.dropna()
    cum = pnl.cumsum()
    peak = cum.cummax()
    dd = cum - peak  # always <= 0

    max_dd = float(dd.min())

    # Drawdown duration: longest consecutive run below the rolling peak
    in_dd = dd < 0
    max_dur = cur_dur = 0
    for v in in_dd:
        if v:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
        else:
            cur_dur = 0

    return max_dd, max_dur


def compute_calmar(pnl: pd.Series) -> float:
    """
    Calmar ratio: annualized P&L / |max drawdown|.

    A Calmar of 1 means you earn your max drawdown back every year.
    A Calmar of 3 is considered strong. Returns 0 if no drawdown.
    """
    max_dd, _ = compute_max_drawdown(pnl)
    if max_dd == 0:
        return 0.0
    n_years = len(pnl.dropna()) / TRADING_DAYS
    annualized = pnl.dropna().sum() / n_years if n_years > 0 else 0.0
    return float(annualized / abs(max_dd))


def compute_var(pnl: pd.Series, confidence: float = 0.99) -> float:
    """
    Historical 1-day VaR at the given confidence level.

    Returns a positive number (the loss threshold). A 99% VaR of $1000
    means there's a 1% chance of losing more than $1000 tomorrow.

    Uses historical simulation (non-parametric) — no normality assumption.
    """
    pnl = pnl.dropna()
    if len(pnl) == 0:
        return 0.0
    return float(-np.percentile(pnl, (1 - confidence) * 100))


def compute_es(pnl: pd.Series, confidence: float = 0.99) -> float:
    """
    Expected Shortfall (CVaR) at the given confidence level.

    The expected loss *given* that you're in the tail beyond VaR.
    Always >= VaR. Preferred over VaR by modern risk management because
    it captures tail severity, not just threshold.
    """
    pnl = pnl.dropna()
    var = compute_var(pnl, confidence)
    tail = pnl[pnl <= -var]
    return float(-tail.mean()) if len(tail) > 0 else var


# ---------------------------------------------------------------------------
# Full tearsheet
# ---------------------------------------------------------------------------

def tearsheet(pnl: pd.Series, label: str = "") -> dict:
    """
    Complete performance tearsheet from a daily P&L series.

    Returns a dict suitable for printing or converting to a report row.
    """
    pnl = pnl.dropna()
    n_days = len(pnl)
    if n_days == 0:
        return {"label": label, "error": "empty P&L series"}

    n_years = n_days / TRADING_DAYS
    max_dd, dd_dur = compute_max_drawdown(pnl)

    return {
        "label":                 label,
        "n_days":                n_days,
        "sharpe":                round(compute_sharpe(pnl), 3),
        "sortino":               round(compute_sortino(pnl), 3),
        "calmar":                round(compute_calmar(pnl), 3),
        "total_pnl":             round(float(pnl.sum()), 2),
        "annualized_pnl":        round(float(pnl.sum() / n_years), 2) if n_years > 0 else 0.0,
        "avg_daily_pnl":         round(float(pnl.mean()), 4),
        "daily_vol":             round(float(pnl.std(ddof=1)), 4),
        "max_drawdown":          round(max_dd, 2),
        "drawdown_duration_days": dd_dur,
        "var_99":                round(compute_var(pnl), 2),
        "es_99":                 round(compute_es(pnl), 2),
        "win_rate":              round(float((pnl > 0).mean()), 3),
        "best_day":              round(float(pnl.max()), 2),
        "worst_day":             round(float(pnl.min()), 2),
    }


# ---------------------------------------------------------------------------
# Walk-forward validation
# ---------------------------------------------------------------------------

def walk_forward(
    daily_pnl: pd.Series,
    train_days: int = 252,
    test_days: int  = 63,
) -> pd.DataFrame:
    """
    Walk-forward Sharpe validation on a pre-computed daily P&L series.

    Slides a (train_days, test_days) window across the series. Test windows
    are non-overlapping; training windows overlap. Returns a DataFrame with
    in-sample and out-of-sample Sharpe + P&L per window.

    Why this matters:
        If in-sample Sharpe >> out-of-sample Sharpe across all windows, the
        strategy is overfitted to historical noise. A ratio close to 1 and
        positive out-of-sample Sharpe across most windows is evidence of
        genuine edge.

    Note: parameters are NOT re-optimised per window. This is walk-forward
    validation, not optimization. The Kalman filter adapts online so there
    is no offline parameter sweep to validate. What we test is whether the
    fixed strategy architecture (entry/exit thresholds, lookback window)
    generalises across different market periods.
    """
    pnl = daily_pnl.dropna()
    n = len(pnl)
    records = []

    start = 0
    while start + train_days + test_days <= n:
        train = pnl.iloc[start : start + train_days]
        test  = pnl.iloc[start + train_days : start + train_days + test_days]

        records.append({
            "window_start":          pnl.index[start],
            "test_start":            pnl.index[start + train_days],
            "test_end":              pnl.index[start + train_days + test_days - 1],
            "in_sample_sharpe":      round(compute_sharpe(train), 3),
            "out_of_sample_sharpe":  round(compute_sharpe(test),  3),
            "in_sample_pnl":         round(float(train.sum()), 2),
            "out_of_sample_pnl":     round(float(test.sum()),  2),
        })
        start += test_days  # slide by test_days → non-overlapping test windows

    return pd.DataFrame(records)
