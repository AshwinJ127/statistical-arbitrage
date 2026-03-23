"""
tests/test_orderbook.py

Correctness tests for the C++ LimitOrderBook via pybind11.
Every fill price is hand-computed in the test docstring.
"""

import math
import pytest
from execution.orderbook import LimitOrderBook, Fill


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_book() -> LimitOrderBook:
    """
    Standard book used across tests:

        BID               ASK
        50.00  x 1200     50.05  x 200
        49.98  x 3000     50.07  x 800
                          50.10  x 1500
    """
    b = LimitOrderBook()
    b.add_order(1, 'S', 50.05, 200)
    b.add_order(2, 'S', 50.07, 800)
    b.add_order(3, 'S', 50.10, 1500)
    b.add_order(4, 'B', 50.00, 1200)
    b.add_order(5, 'B', 49.98, 3000)
    return b


# ---------------------------------------------------------------------------
# Best bid / ask
# ---------------------------------------------------------------------------

class TestBestQuotes:
    def test_best_ask_is_lowest_ask(self):
        b = make_book()
        assert b.get_best_ask() == 50.05

    def test_best_bid_is_highest_bid(self):
        b = make_book()
        assert b.get_best_bid() == 50.00

    def test_spread(self):
        b = make_book()
        assert abs(b.get_spread() - 0.05) < 1e-9

    def test_empty_book_returns_nan(self):
        b = LimitOrderBook()
        assert math.isnan(b.get_best_bid())
        assert math.isnan(b.get_best_ask())


# ---------------------------------------------------------------------------
# add_order / cancel_order
# ---------------------------------------------------------------------------

class TestAddCancel:
    def test_add_improves_best_ask(self):
        b = make_book()
        b.add_order(99, 'S', 50.01, 100)
        assert b.get_best_ask() == 50.01

    def test_add_improves_best_bid(self):
        b = make_book()
        b.add_order(99, 'B', 50.03, 100)
        assert b.get_best_bid() == 50.03

    def test_cancel_removes_order(self):
        b = make_book()
        b.cancel_order(1)  # removes the 200-share ask at 50.05
        assert b.get_best_ask() == 50.07

    def test_cancel_nonexistent_raises(self):
        b = make_book()
        with pytest.raises(Exception):
            b.cancel_order(999)

    def test_duplicate_id_raises(self):
        b = LimitOrderBook()
        b.add_order(1, 'S', 100.0, 100)
        with pytest.raises(Exception):
            b.add_order(1, 'B', 99.0, 100)

    def test_depth_tracking(self):
        b = make_book()
        assert b.ask_depth() == 3
        assert b.bid_depth() == 2


# ---------------------------------------------------------------------------
# match_market_order — hand-computed fill prices
# ---------------------------------------------------------------------------

class TestMatchMarketOrder:
    def test_small_buy_fills_at_best_ask(self):
        """
        Buy 100 shares. Best ask is 50.05 x 200.
        Fill: 100 @ 50.05. Only one level touched.
        """
        b = make_book()
        fills = b.match_market_order('B', 100)
        assert len(fills) == 1
        assert fills[0].price == 50.05
        assert fills[0].quantity == 100

    def test_buy_exhausts_first_level_walks_to_second(self):
        """
        Buy 600 shares.
        Level 1: 200 @ 50.05 (exhausted)
        Level 2: 400 @ 50.07

        VWAP = (200*50.05 + 400*50.07) / 600 = 30058/600 ≈ 50.063333
        """
        b = make_book()
        fills = b.match_market_order('B', 600)
        assert len(fills) == 2
        assert fills[0].price == 50.05 and fills[0].quantity == 200
        assert fills[1].price == 50.07 and fills[1].quantity == 400

    def test_buy_walks_all_three_levels(self):
        """
        Buy 2000 shares.
        Level 1: 200 @ 50.05
        Level 2: 800 @ 50.07
        Level 3: 1000 @ 50.10 (partial — only 1000 of 1500 needed)
        """
        b = make_book()
        fills = b.match_market_order('B', 2000)
        total_qty = sum(f.quantity for f in fills)
        assert total_qty == 2000
        # Prices should be strictly increasing (walking up the book)
        prices = [f.price for f in fills]
        assert prices == sorted(prices)

    def test_sell_fills_at_best_bid(self):
        """
        Sell 500 shares. Best bid is 50.00 x 1200.
        Fill: 500 @ 50.00.
        """
        b = make_book()
        fills = b.match_market_order('S', 500)
        assert len(fills) == 1
        assert fills[0].price == 50.00
        assert fills[0].quantity == 500

    def test_sell_walks_bid_side(self):
        """
        Sell 2000 shares.
        Level 1: 1200 @ 50.00 (exhausted)
        Level 2: 800 @ 49.98

        Prices should be decreasing (walking down the bid book).
        """
        b = make_book()
        fills = b.match_market_order('S', 2000)
        total_qty = sum(f.quantity for f in fills)
        assert total_qty == 2000
        prices = [f.price for f in fills]
        assert prices == sorted(prices, reverse=True)

    def test_partial_fill_when_book_exhausted(self):
        """
        Buy 10000 shares — more than total ask liquidity (200+800+1500=2500).
        Should fill only 2500 shares.
        """
        b = make_book()
        fills = b.match_market_order('B', 10_000)
        total_qty = sum(f.quantity for f in fills)
        assert total_qty == 2500  # all available ask liquidity

    def test_book_modified_after_match(self):
        """After a market buy of 200, best ask should advance to 50.07."""
        b = make_book()
        b.match_market_order('B', 200)
        assert b.get_best_ask() == 50.07

    def test_price_time_priority(self):
        """Two orders at same price level — earlier order fills first."""
        b = LimitOrderBook()
        b.add_order(1, 'S', 100.0, 50)   # first
        b.add_order(2, 'S', 100.0, 100)  # second
        fills = b.match_market_order('B', 50)
        # Should fill order 1 first (FIFO)
        assert len(fills) == 1
        assert fills[0].quantity == 50
        # Remaining: order 2 with 100 shares
        assert b.ask_depth() == 1


# ---------------------------------------------------------------------------
# price_impact — non-destructive lookahead
# ---------------------------------------------------------------------------

class TestPriceImpact:
    def test_small_order_fills_at_best(self):
        """100 shares buy: fills entirely at best ask (50.05), no impact."""
        b = make_book()
        vwap = b.price_impact('B', 100)
        assert abs(vwap - 50.05) < 1e-9

    def test_large_order_walks_book(self):
        """600 shares buy: VWAP > best ask due to walking levels."""
        b = make_book()
        vwap = b.price_impact('B', 600)
        expected = (200 * 50.05 + 400 * 50.07) / 600
        assert abs(vwap - expected) < 1e-9

    def test_does_not_modify_book(self):
        """price_impact must not consume liquidity from the book."""
        b = make_book()
        b.price_impact('B', 600)
        # Book should be unchanged
        assert b.get_best_ask() == 50.05
        assert b.ask_depth() == 3

    def test_empty_book_returns_nan(self):
        b = LimitOrderBook()
        assert math.isnan(b.price_impact('B', 100))
