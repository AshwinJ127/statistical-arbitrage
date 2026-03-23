"""
tests/test_live.py

Unit tests for live/trader.py components.

All tests run without a network connection — the Alpaca client is injected
as None or mocked. The testable components (LatencyProfiler, CircuitBreaker,
OrderManager, LiveTrader) are fully deterministic.
"""

import time
import pytest
import numpy as np

from live.trader import (
    LatencyProfiler,
    CircuitBreaker,
    OrderManager,
    OrderState,
    LiveOrder,
    LiveTrader,
)


# ---------------------------------------------------------------------------
# LatencyProfiler
# ---------------------------------------------------------------------------

class TestLatencyProfiler:
    def test_records_segment(self):
        p = LatencyProfiler()
        t0 = p.start("test")
        time.sleep(0.001)  # 1ms
        elapsed = p.end("test", t0)
        assert elapsed > 0.5  # at least 0.5ms

    def test_percentiles_computed_correctly(self):
        """
        Record 100 values of known latency: 1ms each.
        p50 ≈ p95 ≈ p99 ≈ 1.0 (within tolerance for sleep imprecision).
        """
        p = LatencyProfiler()
        for _ in range(100):
            p.record("seg", 1.0)
        stats = p.percentiles()["seg"]
        assert abs(stats["p50_ms"] - 1.0) < 1e-9
        assert abs(stats["p99_ms"] - 1.0) < 1e-9
        assert stats["n"] == 100

    def test_percentile_order(self):
        """p50 <= p95 <= p99 always."""
        p = LatencyProfiler()
        rng = np.random.default_rng(0)
        for v in rng.exponential(10, 200):
            p.record("net", float(v))
        stats = p.percentiles()["net"]
        assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]

    def test_multiple_segments(self):
        p = LatencyProfiler()
        p.record("signal", 22.0)
        p.record("order", 3.0)
        pcts = p.percentiles()
        assert "signal" in pcts
        assert "order" in pcts

    def test_summary_table_is_string(self):
        p = LatencyProfiler()
        p.record("signal_computation", 22.5)
        p.record("order_submission", 2.1)
        table = p.summary_table()
        assert isinstance(table, str)
        assert "signal_computation" in table
        assert "p50" in table

    def test_empty_returns_message(self):
        p = LatencyProfiler()
        assert "No latency" in p.summary_table()

    def test_reset_clears_data(self):
        p = LatencyProfiler()
        p.record("seg", 5.0)
        p.reset()
        assert p.percentiles() == {}


# ---------------------------------------------------------------------------
# CircuitBreaker
# ---------------------------------------------------------------------------

class TestCircuitBreaker:
    def test_not_triggered_initially(self):
        cb = CircuitBreaker()
        assert not cb.is_triggered

    def test_daily_loss_trips_breaker(self):
        """Losing more than daily_loss_limit in one day trips the breaker."""
        cb = CircuitBreaker(daily_loss_limit=-1000.0)
        cb.update_pnl(-500.0)
        assert not cb.is_triggered
        cb.update_pnl(-600.0)  # total daily = -1100 < -1000
        assert cb.is_triggered
        assert "Daily loss" in cb.reason

    def test_drawdown_trips_breaker(self):
        """
        Cumulative drawdown beyond limit trips the breaker.
        Set daily_loss_limit very negative so it doesn't fire first.
        """
        cb = CircuitBreaker(daily_loss_limit=-100_000.0, drawdown_limit=-5000.0)
        cb.update_pnl(10_000.0)  # peak = 10000
        cb.update_pnl(-16_000.0) # total = -6000, drawdown = -16000 < -5000
        assert cb.is_triggered
        assert "Drawdown" in cb.reason

    def test_position_size_trips_breaker(self):
        """Order notional above limit trips the breaker."""
        cb = CircuitBreaker(position_limit=100_000.0)
        tripped = cb.check_position_size("AAPL", 1000, 200.0)  # 200k > 100k
        assert tripped
        assert cb.is_triggered
        assert "notional" in cb.reason.lower() or "Position" in cb.reason

    def test_position_within_limit_does_not_trip(self):
        cb = CircuitBreaker(position_limit=100_000.0)
        tripped = cb.check_position_size("AAPL", 100, 200.0)  # 20k < 100k
        assert not tripped
        assert not cb.is_triggered

    def test_reset_daily_clears_daily_pnl(self):
        """reset_daily() zeroes the daily counter but keeps cumulative."""
        cb = CircuitBreaker(daily_loss_limit=-1000.0)
        cb.update_pnl(-900.0)
        assert not cb.is_triggered
        cb.reset_daily()
        # Daily loss counter reset; a fresh -900 should not trip
        cb.update_pnl(-900.0)
        assert not cb.is_triggered

    def test_manual_reset_clears_breaker(self):
        cb = CircuitBreaker(daily_loss_limit=-100.0)
        cb.update_pnl(-500.0)
        assert cb.is_triggered
        cb.reset("Investigated — data feed glitch confirmed, not a real loss")
        assert not cb.is_triggered
        assert cb.reason == ""

    def test_triggered_breaker_stays_triggered(self):
        """Once triggered, further P&L updates don't un-trigger it."""
        cb = CircuitBreaker(daily_loss_limit=-100.0)
        cb.update_pnl(-200.0)
        assert cb.is_triggered
        cb.update_pnl(1000.0)  # big gain
        assert cb.is_triggered  # still triggered

    def test_invalid_limits_raise(self):
        with pytest.raises(ValueError):
            CircuitBreaker(daily_loss_limit=100.0)   # must be negative
        with pytest.raises(ValueError):
            CircuitBreaker(drawdown_limit=100.0)     # must be negative
        with pytest.raises(ValueError):
            CircuitBreaker(position_limit=-1.0)      # must be positive

    def test_drawdown_resets_on_new_peak(self):
        """After a new high, drawdown is measured from that new peak."""
        cb = CircuitBreaker(drawdown_limit=-5000.0)
        cb.update_pnl(3000.0)   # peak = 3000
        cb.update_pnl(-2000.0)  # total = 1000, drawdown = -2000, ok
        cb.update_pnl(5000.0)   # total = 6000, new peak
        cb.update_pnl(-3000.0)  # drawdown = -3000, still ok
        assert not cb.is_triggered

    def test_daily_pnl_property(self):
        cb = CircuitBreaker()
        cb.update_pnl(-300.0)
        cb.update_pnl(100.0)
        assert abs(cb.daily_pnl - (-200.0)) < 1e-9


# ---------------------------------------------------------------------------
# OrderManager
# ---------------------------------------------------------------------------

class TestOrderManager:
    def test_create_order(self):
        om = OrderManager()
        order = om.create("AAPL", "BUY", 100)
        assert order.state == OrderState.PENDING
        assert order.symbol == "AAPL"
        assert order.qty == 100

    def test_valid_transition_pending_to_submitted(self):
        om = OrderManager()
        order = om.create("AAPL", "BUY", 100)
        t_ns = time.perf_counter_ns()
        updated = om.transition(order.id, OrderState.SUBMITTED, submitted_ns=t_ns)
        assert updated.state == OrderState.SUBMITTED
        assert updated.submitted_ns == t_ns

    def test_full_fill_lifecycle(self):
        """PENDING → SUBMITTED → ACCEPTED → FILLED."""
        om = OrderManager()
        order = om.create("AAPL", "BUY", 100)
        om.transition(order.id, OrderState.SUBMITTED)
        om.transition(order.id, OrderState.ACCEPTED)
        t_fill = time.perf_counter_ns()
        om.transition(order.id, OrderState.FILLED,
                      filled_qty=100, avg_fill_price=150.0, filled_ns=t_fill)
        o = om.get(order.id)
        assert o.state == OrderState.FILLED
        assert o.filled_qty == 100
        assert o.avg_fill_price == 150.0

    def test_partial_fill_then_full_fill(self):
        """ACCEPTED → PARTIAL → FILLED."""
        om = OrderManager()
        order = om.create("AAPL", "BUY", 200)
        om.transition(order.id, OrderState.SUBMITTED)
        om.transition(order.id, OrderState.ACCEPTED)
        om.transition(order.id, OrderState.PARTIAL, filled_qty=100)
        om.transition(order.id, OrderState.FILLED,  filled_qty=200)
        assert om.get(order.id).state == OrderState.FILLED

    def test_cancel_from_accepted(self):
        """ACCEPTED → CANCELED is valid."""
        om = OrderManager()
        order = om.create("AAPL", "SELL", 50)
        om.transition(order.id, OrderState.SUBMITTED)
        om.transition(order.id, OrderState.ACCEPTED)
        om.transition(order.id, OrderState.CANCELED)
        assert om.get(order.id).state == OrderState.CANCELED

    def test_invalid_transition_raises(self):
        """PENDING → FILLED is invalid. Should raise ValueError."""
        om = OrderManager()
        order = om.create("AAPL", "BUY", 100)
        with pytest.raises(ValueError, match="Invalid transition"):
            om.transition(order.id, OrderState.FILLED)

    def test_filled_order_is_terminal(self):
        om = OrderManager()
        order = om.create("AAPL", "BUY", 100)
        om.transition(order.id, OrderState.SUBMITTED)
        om.transition(order.id, OrderState.ACCEPTED)
        om.transition(order.id, OrderState.FILLED, filled_qty=100)
        assert om.get(order.id).is_terminal()

    def test_no_transition_from_filled(self):
        """Terminal states cannot transition to anything."""
        om = OrderManager()
        order = om.create("AAPL", "BUY", 100)
        om.transition(order.id, OrderState.SUBMITTED)
        om.transition(order.id, OrderState.ACCEPTED)
        om.transition(order.id, OrderState.FILLED, filled_qty=100)
        with pytest.raises(ValueError):
            om.transition(order.id, OrderState.CANCELED)

    def test_open_orders_excludes_terminal(self):
        om = OrderManager()
        o1 = om.create("AAPL", "BUY", 100)
        o2 = om.create("GS", "SELL", 50)
        om.transition(o1.id, OrderState.SUBMITTED)
        om.transition(o1.id, OrderState.ACCEPTED)
        om.transition(o1.id, OrderState.FILLED, filled_qty=100)
        open_ids = [o.id for o in om.open_orders()]
        assert o1.id not in open_ids
        assert o2.id in open_ids

    def test_fill_latency_ms(self):
        om = OrderManager()
        order = om.create("AAPL", "BUY", 100)
        t_submit = time.perf_counter_ns()
        om.transition(order.id, OrderState.SUBMITTED, submitted_ns=t_submit)
        om.transition(order.id, OrderState.ACCEPTED)
        time.sleep(0.005)  # 5ms
        t_fill = time.perf_counter_ns()
        om.transition(order.id, OrderState.FILLED, filled_qty=100, filled_ns=t_fill)
        lat = om.get(order.id).fill_latency_ms()
        assert lat is not None
        assert lat > 3.0  # at least 3ms

    def test_custom_order_id(self):
        om = OrderManager()
        order = om.create("AAPL", "BUY", 100, order_id="my-order-123")
        assert order.id == "my-order-123"
        assert om.get("my-order-123") is order


# ---------------------------------------------------------------------------
# LiveTrader
# ---------------------------------------------------------------------------

class TestLiveTrader:
    def _make_trader(self, **cb_kwargs) -> LiveTrader:
        return LiveTrader(
            circuit_breaker=CircuitBreaker(**cb_kwargs),
            order_manager=OrderManager(),
            profiler=LatencyProfiler(),
            alpaca_client=None,
        )

    def test_starts_when_breaker_clear(self):
        trader = self._make_trader()
        trader.start()
        assert trader.is_running

    def test_cannot_start_when_breaker_triggered(self):
        trader = self._make_trader(daily_loss_limit=-100.0)
        trader.circuit_breaker.update_pnl(-500.0)
        with pytest.raises(RuntimeError, match="circuit breaker"):
            trader.start()

    def test_is_running_false_when_breaker_trips(self):
        trader = self._make_trader(daily_loss_limit=-100.0)
        trader.start()
        assert trader.is_running
        trader.circuit_breaker.update_pnl(-500.0)
        assert not trader.is_running  # breaker tripped → not running

    def test_stop(self):
        trader = self._make_trader()
        trader.start()
        trader.stop("end of day")
        assert not trader.is_running

    def test_reconcile_clean(self):
        trader = self._make_trader()
        broker  = {"AAPL": 100, "GS": -50}
        local   = {"AAPL": 100, "GS": -50}
        result = trader.reconcile(broker, local)
        assert result == []

    def test_reconcile_discrepancy(self):
        trader = self._make_trader()
        broker = {"AAPL": 100, "GS": -50}
        local  = {"AAPL": 100, "GS": -30}  # mismatch
        result = trader.reconcile(broker, local)
        assert len(result) == 1
        assert "GS" in result[0]

    def test_reconcile_missing_symbol(self):
        """A symbol in broker but not in local (or vice versa) is a discrepancy."""
        trader = self._make_trader()
        broker = {"AAPL": 100}
        local  = {}
        result = trader.reconcile(broker, local)
        assert len(result) == 1

    def test_latency_report_delegates_to_profiler(self):
        trader = self._make_trader()
        trader.profiler.record("signal_computation", 22.5)
        report = trader.latency_report()
        assert "signal_computation" in report


# ---------------------------------------------------------------------------
# Integration: latency profiling on real signal computation
# ---------------------------------------------------------------------------

def test_signal_computation_latency_within_target():
    """
    Measure actual signal computation latency over 20 runs.
    Target: p99 < 100ms (well within our 100ms end-to-end budget).

    This doubles as a regression test: if the Kalman filter implementation
    becomes unexpectedly slow, this test will catch it.
    """
    import sqlite3
    from data.pipeline import DB_PATH
    if not DB_PATH.exists():
        pytest.skip("No data in DB")
    n = DB_PATH.stat().st_size
    if n < 1000:
        pytest.skip("DB appears empty")

    from data.pipeline import get_prices
    from research.signals import SignalGenerator

    prices = get_prices(["BAC", "PNC"], "2019-01-01", "2023-12-31")
    if prices.empty:
        pytest.skip("No price data")

    profiler = LatencyProfiler()
    for _ in range(20):
        t0 = profiler.start("signal_computation")
        gen = SignalGenerator(prices["BAC"], prices["PNC"])
        gen.generate_signals()
        profiler.end("signal_computation", t0)

    stats = profiler.percentiles()["signal_computation"]
    print(f"\nSignal computation: p50={stats['p50_ms']:.1f}ms "
          f"p95={stats['p95_ms']:.1f}ms p99={stats['p99_ms']:.1f}ms")

    assert stats["p99_ms"] < 100.0, (
        f"Signal computation p99 {stats['p99_ms']:.1f}ms exceeds 100ms target"
    )
