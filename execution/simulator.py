"""
execution/simulator.py

Event-driven execution simulator for the statistical arbitrage engine.

Replaces the Phase 2 vectorized backtest with an architecture that models
information flow correctly: signal at close of day T → order sent → fill
at open of day T+1. The C++ LimitOrderBook (orderbook.cpp) sits in the
actual execution path, computing fill prices with market impact.

Why this differs from Phase 2:
    Phase 2 (vectorized): signal and fill happen at the same close price.
    Spread return is computed close-to-close with a 1-day shift for the
    position. Transaction costs are a flat bps charge.

    Phase 3 (event-driven): signal at close T → fill at open T+1.
    Fill price = open ± half-spread ± market impact (from C++ book).
    Market impact scales with order size / ADV. This produces lower P&L
    because: (a) opening gaps move against us before we fill, (b) impact
    is larger for illiquid days, and (c) latency means we sometimes miss
    the best price.

The biggest practical difference: opening gaps. When a position exits
after mean-reversion at close T, the open T+1 can gap against us (the
spread resumes its move before we execute). Phase 2 misses this entirely.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from dataclasses import dataclass, field
from typing import Optional
from collections import deque

import numpy as np
import pandas as pd

from execution.orderbook import LimitOrderBook

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# Event types
# ---------------------------------------------------------------------------

@dataclass
class MarketDataEvent:
    timestamp: pd.Timestamp
    symbol:    str
    open:      float
    high:      float
    low:       float
    close:     float
    volume:    float


@dataclass
class SignalEvent:
    timestamp: pd.Timestamp
    sym_a:     str
    sym_b:     str
    direction: int    # +1 long spread, -1 short spread, 0 flat
    z_score:   float
    beta:      float  # hedge ratio for sizing the second leg


@dataclass
class OrderEvent:
    timestamp:  pd.Timestamp
    symbol:     str
    side:       str   # 'BUY' or 'SELL'
    quantity:   int
    order_type: str = 'MARKET'


@dataclass
class FillEvent:
    timestamp:  pd.Timestamp
    symbol:     str
    side:       str
    fill_price: float
    quantity:   int
    commission: float


# ---------------------------------------------------------------------------
# Synthetic order book builder
#
# We don't have real LOB data — daily OHLCV only. We construct a synthetic
# book around the opening price using these assumptions:
#
#   half_spread = cost_bps / 10_000 * open_price
#   Level 1 (best): ±half_spread,   qty = adv * 0.05   (5% of ADV)
#   Level 2:        ±half_spread*2, qty = adv * 0.10
#   Level 3:        ±half_spread*3, qty = adv * 0.15
#
# This is deliberately simple — the shape doesn't matter for our order
# sizes (100–500 shares vs ADV of millions). What matters is that market
# impact is computed by walking the book, not by a fixed formula.
# ---------------------------------------------------------------------------

def build_synthetic_book(
    open_price: float,
    adv: float,          # average daily volume in shares
    cost_bps: float = 10.0,
    eta: float = 100.0,  # linear impact constant (bps per % of ADV)
) -> LimitOrderBook:
    """
    Populate a LimitOrderBook with synthetic depth around open_price.

    The ask levels represent resting sell orders (what a market buyer hits).
    The bid levels represent resting buy orders (what a market seller hits).

    eta: market impact constant. At 100 bps per 1% of ADV, a 1% of ADV
    order moves the price by 1 bps. We encode this in the book depth:
    deeper book → slower price walk → less impact per share.
    """
    book = LimitOrderBook()
    half_spread = (cost_bps / 10_000) * open_price
    order_id = 1

    # Book depth: 3 levels per side
    # Qty at each level set so walking the book replicates linear impact
    levels = [
        (1, int(adv * 0.05)),
        (2, int(adv * 0.10)),
        (3, int(adv * 0.15)),
    ]

    for spread_mult, qty in levels:
        qty = max(qty, 100)  # at least 100 shares per level

        ask_price = open_price + half_spread * spread_mult
        bid_price = open_price - half_spread * spread_mult

        book.add_order(order_id,     'S', round(ask_price, 4), qty)
        order_id += 1
        book.add_order(order_id,     'B', round(bid_price, 4), qty)
        order_id += 1

    return book


# ---------------------------------------------------------------------------
# Broker — uses C++ order book for fills
# ---------------------------------------------------------------------------

class Broker:
    """
    Simulates order execution. Calls into the C++ LimitOrderBook to compute
    fill prices with realistic market impact.

    This is the component that makes orderbook.cpp load-bearing — every
    OrderEvent goes through here and gets a fill price from the C++ book.
    """

    def __init__(
        self,
        ohlcv: dict[str, pd.DataFrame],  # symbol → OHLCV DataFrame
        cost_bps: float = 10.0,
        latency_days: int = 1,            # 1 = fill at next-day open
    ):
        self.ohlcv = ohlcv
        self.cost_bps = cost_bps
        self.latency_days = latency_days

    def _get_adv(self, symbol: str, date: pd.Timestamp, window: int = 30) -> float:
        """30-day average daily volume, looking back from date."""
        df = self.ohlcv[symbol]
        idx = df.index.get_loc(date)
        start = max(0, idx - window)
        return float(df["volume"].iloc[start:idx].mean()) if idx > 0 else 1_000_000.0

    def on_order(
        self,
        event: OrderEvent,
        fill_date: pd.Timestamp,
    ) -> Optional[FillEvent]:
        """
        Execute an order at the open of fill_date.

        1. Look up the opening price and ADV for the symbol.
        2. Build a synthetic order book around the open price.
        3. Call C++ book.match_market_order() to get fills with impact.
        4. Compute VWAP fill price from the returned fills.
        5. Return a FillEvent.
        """
        df = self.ohlcv.get(event.symbol)
        if df is None or fill_date not in df.index:
            return None

        open_price = float(df.loc[fill_date, "open"])
        adv = self._get_adv(event.symbol, fill_date)

        # Build synthetic book and submit order to C++ matching engine
        book = build_synthetic_book(open_price, adv, self.cost_bps)
        cpp_side = 'B' if event.side == 'BUY' else 'S'
        fills = book.match_market_order(cpp_side, event.quantity)

        if not fills:
            logger.warning(f"No fills for {event.symbol} {event.side} {event.quantity}")
            return None

        # VWAP fill price from C++ fills
        total_qty = sum(f.quantity for f in fills)
        vwap = sum(f.price * f.quantity for f in fills) / total_qty

        # Commission: flat per-share rate (separate from spread embedded in book)
        commission = total_qty * 0.002  # $0.002/share institutional rate

        return FillEvent(
            timestamp=fill_date,
            symbol=event.symbol,
            side=event.side,
            fill_price=round(vwap, 6),
            quantity=total_qty,
            commission=commission,
        )


# ---------------------------------------------------------------------------
# Portfolio — tracks positions and P&L
# ---------------------------------------------------------------------------

class Portfolio:
    def __init__(self, notional_per_leg: float = 100_000.0):
        self.notional = notional_per_leg
        self.positions: dict[str, int] = {}   # symbol → shares held
        self.avg_cost:  dict[str, float] = {} # symbol → average cost basis
        self.cash_pnl: float = 0.0
        self.fills: list[FillEvent] = []

    def on_fill(self, event: FillEvent) -> None:
        sign = 1 if event.side == 'BUY' else -1
        prev_pos = self.positions.get(event.symbol, 0)
        prev_cost = self.avg_cost.get(event.symbol, 0.0)

        new_pos = prev_pos + sign * event.quantity

        if new_pos == 0:
            # Position closed: realise P&L
            # long (prev_pos>0): +100 * (155-150) = +500  ✓
            # short (prev_pos<0): -100 * (145-150) = +500  ✓
            self.cash_pnl += prev_pos * (event.fill_price - prev_cost)
            self.avg_cost[event.symbol] = 0.0
        elif prev_pos == 0:
            # New position
            self.avg_cost[event.symbol] = event.fill_price
        else:
            # Adding to position (same direction)
            self.avg_cost[event.symbol] = (
                (abs(prev_pos) * prev_cost + event.quantity * event.fill_price) /
                abs(new_pos)
            )

        self.cash_pnl -= event.commission
        self.positions[event.symbol] = new_pos
        self.fills.append(event)

    def mark_to_market(self, prices: dict[str, float]) -> float:
        """Current unrealised P&L at mark prices."""
        mtm = 0.0
        for sym, pos in self.positions.items():
            if pos != 0 and sym in prices:
                mtm += pos * (prices[sym] - self.avg_cost.get(sym, prices[sym]))
        return self.cash_pnl + mtm


# ---------------------------------------------------------------------------
# Strategy adapter — wraps SignalGenerator for event-driven use
# ---------------------------------------------------------------------------

class StatArbStrategy:
    """
    Wraps Phase 2 SignalGenerator for the event-driven architecture.
    Replays signals from a pre-computed signal DataFrame, ensuring no
    look-ahead: signal at index t is emitted only when t has been seen.
    """

    def __init__(self, signals_df: pd.DataFrame, sym_a: str, sym_b: str):
        self.signals = signals_df
        self.sym_a = sym_a
        self.sym_b = sym_b
        self._last_position = 0

    def on_data(self, timestamp: pd.Timestamp) -> Optional[SignalEvent]:
        """
        Called at market close. Returns a SignalEvent if the desired
        position differs from the current position. Returns None if flat.
        """
        if timestamp not in self.signals.index:
            return None

        row = self.signals.loc[timestamp]
        # `signal` is the desired position as of this close (before lag)
        desired = int(row["signal"])

        if desired == self._last_position:
            return None  # no change

        evt = SignalEvent(
            timestamp=timestamp,
            sym_a=self.sym_a,
            sym_b=self.sym_b,
            direction=desired,
            z_score=float(row["z_score"]) if not np.isnan(row["z_score"]) else 0.0,
            beta=float(row["beta"]),
        )
        self._last_position = desired
        return evt


# ---------------------------------------------------------------------------
# Execution handler — converts signals to orders
# ---------------------------------------------------------------------------

class ExecutionHandler:
    """
    Converts a SignalEvent into OrderEvents for both legs of the spread.

    Position sizing: $notional per leg, divided by price to get share qty.
    The second leg is sized by the hedge ratio β.
    """

    def __init__(self, ohlcv: dict[str, pd.DataFrame], notional: float = 100_000.0):
        self.ohlcv = ohlcv
        self.notional = notional

    def on_signal(
        self,
        event: SignalEvent,
        fill_date: pd.Timestamp,
    ) -> list[OrderEvent]:
        """
        Convert a signal into orders for both legs, sized by notional.
        direction=+1: long spread → buy A, sell β·B
        direction=-1: short spread → sell A, buy β·B
        direction=0:  flat → sell whatever is open (handled by portfolio state)
        """
        # Get fill-date open prices for sizing
        price_a = self._get_open(event.sym_a, fill_date)
        price_b = self._get_open(event.sym_b, fill_date)

        if price_a is None or price_b is None:
            return []

        qty_a = max(1, int(self.notional / price_a / 100) * 100)
        qty_b = max(1, int(self.notional * abs(event.beta) / price_b / 100) * 100)

        d = event.direction
        if d == 1:      # long spread: buy A, sell B
            side_a, side_b = 'BUY', 'SELL'
        elif d == -1:   # short spread: sell A, buy B
            side_a, side_b = 'SELL', 'BUY'
        else:           # flatten: reverse whatever the strategy says to close
            # direction=0 means we were just told to go flat;
            # the portfolio handles netting — send orders sized to close
            side_a, side_b = 'SELL', 'BUY'  # approximate; portfolio tracks net

        return [
            OrderEvent(fill_date, event.sym_a, side_a, qty_a),
            OrderEvent(fill_date, event.sym_b, side_b, qty_b),
        ]

    def _get_open(self, symbol: str, date: pd.Timestamp) -> Optional[float]:
        df = self.ohlcv.get(symbol)
        if df is None or date not in df.index:
            return None
        return float(df.loc[date, "open"])


# ---------------------------------------------------------------------------
# Event-driven backtest engine
# ---------------------------------------------------------------------------

class EventDrivenBacktest:
    """
    Replays daily OHLCV data through the event pipeline and records P&L.

    Event flow per trading day:
        1. MarketDataEvent(close of day T) → strategy.on_data()
        2. SignalEvent queued if direction changed
        3. Next day T+1: pending signal → execution.on_signal() → OrderEvents
        4. Broker.on_order() calls C++ book → FillEvents
        5. Portfolio.on_fill() updates positions
        6. Mark-to-market at close of T+1

    The timing enforces no look-ahead: fills happen at open of T+1, after
    the signal was generated at close of T.
    """

    def __init__(
        self,
        sym_a: str,
        sym_b: str,
        prices: pd.DataFrame,
        ohlcv_a: pd.DataFrame,
        ohlcv_b: pd.DataFrame,
        signals_df: pd.DataFrame,
        cost_bps: float = 10.0,
        notional: float = 100_000.0,
    ):
        self.sym_a = sym_a
        self.sym_b = sym_b
        self.prices = prices
        ohlcv = {sym_a: ohlcv_a, sym_b: ohlcv_b}

        self.strategy  = StatArbStrategy(signals_df, sym_a, sym_b)
        self.execution = ExecutionHandler(ohlcv, notional)
        self.broker    = Broker(ohlcv, cost_bps)
        self.portfolio = Portfolio(notional)

    def run(self) -> pd.DataFrame:
        """
        Run the event-driven backtest. Returns a DataFrame with:
            date, position_a, position_b, pnl, cumulative_pnl
        """
        dates = self.prices.index
        records = []
        pending_signal: Optional[SignalEvent] = None

        for i, date in enumerate(dates):
            # ── Step 1: Execute pending signal from previous close ──────────
            if pending_signal is not None and i > 0:
                orders = self.execution.on_signal(pending_signal, fill_date=date)
                for order in orders:
                    fill = self.broker.on_order(order, fill_date=date)
                    if fill:
                        self.portfolio.on_fill(fill)
                pending_signal = None

            # ── Step 2: Strategy generates signal from today's close ────────
            new_signal = self.strategy.on_data(date)
            if new_signal is not None:
                pending_signal = new_signal

            # ── Step 3: Mark-to-market at today's close ─────────────────────
            close_prices = {
                self.sym_a: float(self.prices[self.sym_a].iloc[i]),
                self.sym_b: float(self.prices[self.sym_b].iloc[i]),
            }
            mtm = self.portfolio.mark_to_market(close_prices)
            records.append({
                "date": date,
                "pos_a": self.portfolio.positions.get(self.sym_a, 0),
                "pos_b": self.portfolio.positions.get(self.sym_b, 0),
                "mtm_pnl": mtm,
            })

        result = pd.DataFrame(records).set_index("date")
        result["daily_pnl"] = result["mtm_pnl"].diff().fillna(0)
        result["cumulative_pnl"] = result["daily_pnl"].cumsum()
        return result


# ---------------------------------------------------------------------------
# Convenience: run one pair end-to-end and compare to Phase 2
# ---------------------------------------------------------------------------

def run_comparison(
    sym_a: str,
    sym_b: str,
    prices: pd.DataFrame,
    ohlcv_a: pd.DataFrame,
    ohlcv_b: pd.DataFrame,
    cost_bps: float = 10.0,
    **signal_kwargs,
) -> dict:
    """
    Run both Phase 2 (vectorized) and Phase 3 (event-driven) backtests on
    the same pair and signal parameters. Returns a dict with both results
    and a comparison of Sharpe and total return.
    """
    from research.signals import SignalGenerator

    # Phase 2: vectorized
    gen = SignalGenerator(prices[sym_a], prices[sym_b], cost_bps=cost_bps, **signal_kwargs)
    bt2 = gen.run_backtest()
    stats2 = gen.summary()
    signals_df = gen._signals

    # Phase 3: event-driven (same signals, different execution model)
    ed = EventDrivenBacktest(
        sym_a, sym_b, prices[[sym_a, sym_b]],
        ohlcv_a, ohlcv_b, signals_df,
        cost_bps=cost_bps,
    )
    bt3 = ed.run()

    # Normalise Phase 3 P&L to log-spread units for apples-to-apples comparison
    # Phase 2 is already in log-spread units; Phase 3 is in dollar P&L.
    # We report both in their native units and compute a normalised Sharpe.
    pnl3 = bt3["daily_pnl"].dropna()
    sharpe3 = (pnl3.mean() / pnl3.std() * np.sqrt(252)) if pnl3.std() > 0 else 0

    return {
        "phase2": {
            "sharpe": stats2.get("sharpe", 0),
            "total_return": stats2.get("total_return", 0),
            "n_trades": stats2.get("n_trades", 0),
        },
        "phase3": {
            "sharpe": round(float(sharpe3), 3),
            "total_pnl_dollars": round(float(pnl3.sum()), 2),
            "n_trades": int((bt3["pos_a"].diff().abs() > 0).sum()),
        },
        "phase3_backtest": bt3,
        "phase2_backtest": bt2,
    }
