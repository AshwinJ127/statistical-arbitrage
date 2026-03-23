"""
research/signals.py

Signal generation layer for the statistical arbitrage engine.

Takes a pair of price series, estimates OU parameters on a rolling basis
(no look-ahead), generates position signals, and backtests them with
realistic transaction costs.

Design decisions:

- Log prices throughout: spread = log(P_a) - β·log(P_b). Differences
  of log prices are log-returns, which are the natural unit for P&L
  computation and are comparable across different price levels.

- Kalman filter for hedge ratio: updates β every day as new prices arrive.
  More adaptive than rolling OLS when the true relationship drifts.
  The state-space formulation is explained in detail below.
  WARNING: only claim this on your resume if you can derive it from scratch.
  Rolling OLS is available as a fallback via use_kalman=False.

- Rolling z-score (no look-ahead): at time t, the z-score uses only
  data through t. Rolling mean and std use a configurable window.
  The first `zscore_window` bars will have NaN z-scores and no signals.

- Entry/exit state machine: position depends on history and cannot be
  vectorized. A loop is required. This is O(n) — fine for daily data.

- Transaction costs: we model a fixed cost in bps per side per leg.
  A round-trip on a 2-leg spread trade costs 4 * cost_bps / 10000
  (both legs, buy and sell). The break-even z-score is computed from
  this cost and the rolling spread volatility.

- Execution timing: signal at close of day t → position active from
  open of day t+1. P&L accrues from close t to close t+1 for a position
  established at open t+1. The cost of the open-to-close gap on day t+1
  is not modeled here — that's Phase 3's event-driven backtest.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

from data.pipeline import get_prices

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# ---------------------------------------------------------------------------
# Hedge ratio estimation
# ---------------------------------------------------------------------------

def rolling_ols_hedge_ratio(
    log_y: pd.Series,
    log_x: pd.Series,
    window: int = 252,
) -> pd.Series:
    """
    Estimate the hedge ratio at each time t using only the past `window`
    observations. Returns a Series aligned to the input index.

    No look-ahead: at time t we regress log_y[t-window:t] on log_x[t-window:t].
    The first `window` values are NaN.
    """
    betas = pd.Series(index=log_y.index, dtype=float)
    for t in range(window, len(log_y)):
        y_window = log_y.iloc[t - window:t].values
        x_window = log_x.iloc[t - window:t].values
        model = OLS(y_window, add_constant(x_window)).fit()
        betas.iloc[t] = model.params[1]
    return betas


def kalman_hedge_ratio(
    log_y: np.ndarray,
    log_x: np.ndarray,
    Q: float = 1e-5,
    R: float = None,
) -> np.ndarray:
    """
    Estimate a time-varying hedge ratio using a Kalman filter.

    State-space formulation:
        State equation:       β_t = β_{t-1} + w_t,    w_t ~ N(0, Q)
        Observation equation: Y_t = β_t · X_t + v_t,  v_t ~ N(0, R)

    The state β_t is the hedge ratio. The state equation says it evolves
    as a random walk — it can drift slowly. Q controls how fast it can
    change: large Q → reacts quickly to new data (noisy); small Q → stays
    stable (slow to adapt).

    The Kalman gain K_t balances the model prediction vs. new observation:
        - K_t → 1: trust the new data entirely
        - K_t → 0: trust the model prediction entirely

    Two steps per observation:
        Predict:
            β̂_{t|t-1} = β̂_{t-1|t-1}          (hedge ratio unchanged)
            P_{t|t-1}  = P_{t-1|t-1} + Q       (uncertainty grows)

        Update (when new Y_t, X_t arrive):
            K_t        = P_{t|t-1} · X_t / (X_t² · P_{t|t-1} + R)
            β̂_{t|t}   = β̂_{t|t-1} + K_t · (Y_t - β̂_{t|t-1} · X_t)
            P_{t|t}    = (1 - K_t · X_t) · P_{t|t-1}

    Parameters
    ----------
    Q : Process noise variance. Start with 1e-5 and tune.
    R : Observation noise variance. Defaults to var(initial residuals).
    """
    n = len(log_y)
    beta = np.zeros(n)
    P = np.zeros(n)

    # Initialise from first 20 observations using OLS
    init = min(20, n)
    model = OLS(log_y[:init], add_constant(log_x[:init])).fit()
    beta[0] = model.params[1]
    P[0] = 1.0

    if R is None:
        resid = log_y[:init] - beta[0] * log_x[:init]
        R = float(np.var(resid)) if np.var(resid) > 0 else 1e-4

    for t in range(1, n):
        # Predict
        beta_pred = beta[t - 1]
        P_pred = P[t - 1] + Q

        # Update
        x = log_x[t]
        innovation = log_y[t] - beta_pred * x
        S = x ** 2 * P_pred + R
        K = P_pred * x / S
        beta[t] = beta_pred + K * innovation
        P[t] = (1 - K * x) * P_pred

    return beta


# ---------------------------------------------------------------------------
# Spread and z-score
# ---------------------------------------------------------------------------

def compute_spread(
    log_y: pd.Series,
    log_x: pd.Series,
    beta: pd.Series,
) -> pd.Series:
    """
    Compute the spread: spread_t = log(P_a)_t - β_t · log(P_b)_t.
    """
    return log_y - beta * log_x


def rolling_zscore(spread: pd.Series, window: int = 60) -> pd.Series:
    """
    Compute the rolling z-score of the spread.

    z_t = (spread_t - mean(spread_{t-window:t})) / std(spread_{t-window:t})

    No look-ahead: only past data is used at each step.
    First `window` values are NaN.
    """
    roll_mean = spread.rolling(window=window, min_periods=window).mean()
    roll_std = spread.rolling(window=window, min_periods=window).std()
    return (spread - roll_mean) / roll_std


# ---------------------------------------------------------------------------
# OU parameter estimation
# ---------------------------------------------------------------------------

def estimate_ou_params(spread: np.ndarray) -> dict:
    """
    Estimate OU parameters from an AR(1) fit to the spread.

        ΔS_t = λ · S_{t-1} + ε_t

    From the AR(1) coefficients:
        θ = -ln(1 + λ)          (mean-reversion speed, per day)
        μ = constant from fit / (-λ)   (long-run mean)
        σ = std(ε) / sqrt(1 - (1+λ)²) (OU volatility parameter)
        half_life = ln(2) / θ   (days to revert halfway to mean)

    Returns dict with keys: theta, mu, sigma, half_life, lambda_.
    Returns None values if spread is not mean-reverting.
    """
    spread = spread - spread.mean()
    delta = np.diff(spread)
    lag = spread[:-1]

    model = OLS(delta, add_constant(lag)).fit()
    lam = float(model.params[1])
    const = float(model.params[0])
    resid_std = float(np.std(model.resid))

    if lam >= 0:
        return {"theta": None, "mu": None, "sigma": None, "half_life": np.inf, "lambda_": lam}

    theta = -np.log(max(1 + lam, 1e-10))  # guard against log(0) when lam ≈ -1
    mu = -const / lam
    sigma = resid_std / np.sqrt(1 - (1 + lam) ** 2) if abs(1 + lam) < 1 else resid_std
    half_life = np.log(2) / theta

    return {
        "theta": round(theta, 6),
        "mu": round(mu, 6),
        "sigma": round(sigma, 6),
        "half_life": round(half_life, 2),
        "lambda_": round(lam, 6),
    }


def break_even_z(spread_std: float, beta: float, cost_bps: float = 10.0) -> float:
    """
    Minimum z-score entry threshold where expected profit exceeds round-trip costs.

    Round-trip cost for a 2-leg spread trade:
        cost = (1 + |β|) · 2 · cost_bps / 10000
        (factor of 2 for both the buy and sell sides; factor of (1+|β|) for
        both legs weighted by position size)

    Break-even condition:
        z_entry · spread_std > cost
        z_entry_min = cost / spread_std

    Parameters
    ----------
    spread_std : rolling standard deviation of the spread (in log-price units)
    beta       : hedge ratio (determines relative size of the second leg)
    cost_bps   : one-way cost per leg in basis points (bid-ask + commissions)
    """
    round_trip_cost = (1 + abs(beta)) * 2 * cost_bps / 10_000
    return round_trip_cost / spread_std if spread_std > 0 else np.inf


# ---------------------------------------------------------------------------
# Signal generator
# ---------------------------------------------------------------------------

class SignalGenerator:
    """
    Generates position signals for a cointegrated pair and backtests them.

    Parameters
    ----------
    prices_a, prices_b : daily adjusted close price Series for the two legs.
    entry_z    : z-score magnitude to trigger entry (before cost adjustment).
    exit_z     : z-score magnitude to exit (0 = revert to mean).
    stop_z     : z-score magnitude to stop-loss exit.
    zscore_window : rolling window for z-score normalisation (days).
    hedge_window  : lookback for rolling OLS hedge ratio (days). Ignored if
                    use_kalman=True.
    cost_bps   : one-way transaction cost per leg in basis points.
    use_kalman : if True, use Kalman filter for hedge ratio; else rolling OLS.
    kalman_Q   : Kalman process noise. Controls how fast β can change.
    """

    def __init__(
        self,
        prices_a: pd.Series,
        prices_b: pd.Series,
        entry_z: float = 2.0,
        exit_z: float = 0.0,
        stop_z: float = 3.5,
        zscore_window: int = 60,
        hedge_window: int = 252,
        cost_bps: float = 10.0,
        use_kalman: bool = True,
        kalman_Q: float = 1e-5,
    ):
        # Align series to common dates
        common = prices_a.index.intersection(prices_b.index)
        self.prices_a = prices_a.loc[common]
        self.prices_b = prices_b.loc[common]
        self.log_a = np.log(self.prices_a)
        self.log_b = np.log(self.prices_b)

        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.zscore_window = zscore_window
        self.hedge_window = hedge_window
        self.cost_bps = cost_bps
        self.use_kalman = use_kalman
        self.kalman_Q = kalman_Q

        self._signals: pd.DataFrame = None
        self._backtest: pd.DataFrame = None

    def _compute_beta(self) -> pd.Series:
        """Compute hedge ratio series (Kalman or rolling OLS)."""
        if self.use_kalman:
            beta_arr = kalman_hedge_ratio(
                self.log_a.values, self.log_b.values, Q=self.kalman_Q
            )
            return pd.Series(beta_arr, index=self.log_a.index)
        else:
            return rolling_ols_hedge_ratio(
                self.log_a, self.log_b, window=self.hedge_window
            )

    def generate_signals(self) -> pd.DataFrame:
        """
        Compute spread, z-score, and position signals.

        Position state machine (no vectorisation — each step depends on prior):
            +1 = long spread  (long A, short β·B)
            -1 = short spread (short A, long β·B)
             0 = flat

        Entry: open new position when |z| >= effective_entry_z AND currently flat.
        Exit:  close position when z crosses exit_z toward zero (default z=0).
        Stop:  close position when |z| >= stop_z (relationship may have broken).

        Effective entry threshold = max(entry_z, break_even_z) so we never
        enter a trade where expected profit < transaction cost.

        Execution timing: signal generated at close of day t → position
        is active starting day t+1. The signal column contains today's
        desired position; the position column is signal.shift(1).
        """
        beta = self._compute_beta()
        spread = compute_spread(self.log_a, self.log_b, beta)
        z = rolling_zscore(spread, window=self.zscore_window)

        n = len(spread)
        position = np.zeros(n)
        signal = np.zeros(n)
        effective_entry = np.full(n, self.entry_z)

        # State machine
        pos = 0  # current open position
        for t in range(1, n):
            if np.isnan(z.iloc[t]):
                continue

            z_t = z.iloc[t]

            # Compute break-even threshold using rolling spread std (no look-ahead)
            if t >= self.zscore_window:
                roll_std = float(spread.iloc[t - self.zscore_window:t].std())
                bev = break_even_z(roll_std, float(beta.iloc[t]), self.cost_bps)
                eff_entry = max(self.entry_z, bev)
            else:
                eff_entry = self.entry_z
            effective_entry[t] = eff_entry

            # Stop-loss: exit any open position
            if pos != 0 and abs(z_t) >= self.stop_z:
                pos = 0

            # Exit: spread reverted past exit threshold toward zero
            elif pos == 1 and z_t >= -self.exit_z:
                pos = 0
            elif pos == -1 and z_t <= self.exit_z:
                pos = 0

            # Entry: only when flat
            elif pos == 0:
                if z_t <= -eff_entry:
                    pos = 1   # long spread (expect upward reversion)
                elif z_t >= eff_entry:
                    pos = -1  # short spread (expect downward reversion)

            signal[t] = pos

        # Signal at t → position active at t+1 (execution timing)
        position = np.roll(signal, 1)
        position[0] = 0

        self._signals = pd.DataFrame({
            "spread": spread,
            "z_score": z,
            "beta": beta,
            "signal": signal,
            "position": position,
            "effective_entry_z": effective_entry,
        }, index=spread.index)

        return self._signals

    def run_backtest(self) -> pd.DataFrame:
        """
        Compute daily P&L from the signals.

        P&L mechanics:
            - spread_return_t = spread_t - spread_{t-1}  (in log units)
            - strategy_pnl_t  = position_t · spread_return_t
            - transaction_cost applied when position changes (entry or exit)
              cost = (1 + |β|) · cost_bps / 10000 (one side of round-trip)

        Returns DataFrame with columns:
            date, position, spread, z_score, pnl, cumulative_pnl
        """
        if self._signals is None:
            self.generate_signals()

        sig = self._signals
        spread_return = sig["spread"].diff()
        position = sig["position"]
        beta = sig["beta"]

        # Raw strategy return
        raw_pnl = position * spread_return

        # Transaction costs on position changes
        position_change = position.diff().abs()
        cost_per_change = (1 + beta.abs()) * self.cost_bps / 10_000
        cost = position_change * cost_per_change

        pnl = raw_pnl - cost
        cumulative_pnl = pnl.cumsum()

        self._backtest = pd.DataFrame({
            "position": position,
            "spread": sig["spread"],
            "z_score": sig["z_score"],
            "pnl": pnl,
            "cumulative_pnl": cumulative_pnl,
        }, index=sig.index).dropna(subset=["z_score"])

        return self._backtest

    def summary(self) -> dict:
        """
        Compute risk-adjusted performance metrics for the backtest.

        Returns dict with: sharpe, sortino, max_drawdown, total_return,
        n_trades, win_rate, avg_holding_days.
        """
        if self._backtest is None:
            self.run_backtest()

        pnl = self._backtest["pnl"].dropna()
        pos = self._backtest["position"]

        if pnl.std() == 0 or len(pnl) < 20:
            return {}

        # Sharpe (annualised, daily data)
        sharpe = pnl.mean() / pnl.std() * np.sqrt(252)

        # Sortino (only downside deviation)
        downside = pnl[pnl < 0]
        sortino = (pnl.mean() / downside.std() * np.sqrt(252)) if len(downside) > 0 else np.inf

        # Max drawdown
        cum = pnl.cumsum()
        roll_max = cum.cummax()
        drawdown = cum - roll_max
        max_drawdown = float(drawdown.min())

        # Trade counting: a trade starts when position goes from 0 to nonzero
        entries = ((pos != 0) & (pos.shift(1) == 0)).sum()

        # Win rate: fraction of trades that closed profitably
        # Group by trade (consecutive same-direction positions)
        trade_pnl = []
        in_trade = False
        trade_acc = 0.0
        for p, r in zip(pos.values, pnl.values):
            if p != 0 and not in_trade:
                in_trade = True
                trade_acc = r
            elif p != 0 and in_trade:
                trade_acc += r
            elif p == 0 and in_trade:
                trade_pnl.append(trade_acc)
                trade_acc = 0.0
                in_trade = False
        if in_trade:
            trade_pnl.append(trade_acc)

        win_rate = sum(1 for t in trade_pnl if t > 0) / len(trade_pnl) if trade_pnl else 0

        # Average holding period
        holding_days = (pos != 0).sum() / max(len(trade_pnl), 1)

        return {
            "sharpe": round(float(sharpe), 3),
            "sortino": round(float(sortino), 3),
            "max_drawdown": round(max_drawdown, 4),
            "total_return": round(float(pnl.sum()), 4),
            "n_trades": int(entries),
            "win_rate": round(win_rate, 3),
            "avg_holding_days": round(holding_days, 1),
        }


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def run_pair(
    sym_a: str,
    sym_b: str,
    prices: pd.DataFrame,
    **kwargs,
) -> tuple[pd.DataFrame, dict]:
    """
    Run signal generation and backtest for one pair.

    Returns (backtest_df, summary_dict).
    """
    gen = SignalGenerator(prices[sym_a], prices[sym_b], **kwargs)
    bt = gen.run_backtest()
    stats = gen.summary()
    return bt, stats


# ---------------------------------------------------------------------------
# Entrypoint: backtest all candidate pairs
# ---------------------------------------------------------------------------

# Pairs to backtest for Phase 2.
# BAC/PNC survived strict FDR correction (q=0.05).
# GS/MS and KO/PEP have strong economic rationale (same sector) and low
# raw p-values (0.026, 0.032) but did not survive FDR correction.
# We test them as "candidate pairs" — the backtest is the second validation.
CANDIDATE_PAIRS = [
    ("BAC", "PNC"),   # commercial banks — FDR survivor
    ("GS",  "MS"),    # investment banks — economic candidate
    ("KO",  "PEP"),   # beverages — economic candidate
]

if __name__ == "__main__":
    prices = get_prices(
        list({s for pair in CANDIDATE_PAIRS for s in pair}),
        "2018-01-01", "2023-12-31",
    )

    print(f"\n{'='*70}")
    print(f"{'PAIR':<12} {'SHARPE':>8} {'SORTINO':>9} {'MAX DD':>9} "
          f"{'TOTAL RET':>11} {'N TRADES':>10} {'WIN RATE':>10}")
    print(f"{'='*70}")

    results = {}
    for sym_a, sym_b in CANDIDATE_PAIRS:
        bt, stats = run_pair(sym_a, sym_b, prices, use_kalman=True)
        results[(sym_a, sym_b)] = (bt, stats)

        label = f"{sym_a}/{sym_b}"
        if stats:
            print(
                f"{label:<12} {stats['sharpe']:>8.3f} {stats['sortino']:>9.3f} "
                f"{stats['max_drawdown']:>9.4f} {stats['total_return']:>11.4f} "
                f"{stats['n_trades']:>10d} {stats['win_rate']:>10.1%}"
            )
        else:
            print(f"{label:<12} {'insufficient data':>50}")

    print(f"{'='*70}\n")

    # Save each pair's backtest
    for (sym_a, sym_b), (bt, _) in results.items():
        out = Path(__file__).parent.parent / "results" / f"backtest_{sym_a}_{sym_b}.csv"
        bt.to_csv(out)
        logger.info(f"Saved {out.name}")
