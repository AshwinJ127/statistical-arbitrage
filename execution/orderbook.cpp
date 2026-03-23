/*
 * execution/orderbook.cpp
 *
 * Limit Order Book for the statistical arbitrage execution layer.
 * Exposed to Python via pybind11 and called by ExecutionSimulator
 * to compute realistic fill prices with market impact.
 *
 * Data structure choices (justify every decision):
 *
 * Bid side:  std::map<double, std::deque<Order>> bids
 *   - map: red-black tree, O(log n) insert/lookup, keys sorted ascending.
 *     Best bid = rbegin() (largest price). Natural ordering without tricks.
 *   - deque<Order> at each level: O(1) push_back (new orders) and pop_front
 *     (FIFO fills). Matches exchange price-time priority exactly.
 *
 * Ask side:  std::map<double, std::deque<Order>> asks
 *   - Same structure. Best ask = begin() (smallest price).
 *
 * Order lookup: std::unordered_map<int, std::pair<char,double>> order_index
 *   - Maps order_id → (side, price) for O(1) cancel.
 *     Without this, cancel would be O(n) scan through the book.
 *   - char side + double price uniquely identifies the deque in the map
 *     where the order lives.
 *
 * Alternative considered: std::priority_queue
 *   Rejected because: no O(1) cancel, and no access to non-top elements
 *   for walking depth during matching.
 */

#include <map>
#include <deque>
#include <unordered_map>
#include <vector>
#include <stdexcept>
#include <limits>
#include <numeric>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

struct Fill {
    double price;
    int    quantity;
};

// ---------------------------------------------------------------------------
// Internal types
// ---------------------------------------------------------------------------

struct Order {
    int    id;
    char   side;     // 'B' = bid, 'S' = ask
    double price;
    int    quantity;
};

// ---------------------------------------------------------------------------
// LimitOrderBook
// ---------------------------------------------------------------------------

class LimitOrderBook {
public:
    /*
     * add_order(id, side, price, qty)
     *
     * Places a passive limit order in the book. Does NOT match — that is
     * done by match_market_order. In real exchanges, add_order would check
     * for immediate crossing (a marketable limit order) but for simulation
     * purposes we separate the two.
     *
     * O(log n) for map insertion.
     */
    void add_order(int id, char side, double price, int qty) {
        if (order_index.count(id))
            throw std::invalid_argument("Duplicate order id: " + std::to_string(id));

        Order o{id, side, price, qty};

        if (side == 'B') {
            bids[price].push_back(o);
        } else if (side == 'S') {
            asks[price].push_back(o);
        } else {
            throw std::invalid_argument("Side must be 'B' or 'S'");
        }

        order_index[id] = {side, price};
    }

    /*
     * cancel_order(id)
     *
     * Removes a resting limit order by ID.
     * O(1) lookup via order_index, O(n) scan within the deque at that level.
     * For a production system with cancel-heavy flow, each order would store
     * a deque iterator for O(1) removal (at the cost of iterator stability).
     * For simulation with small books, O(n) within a level is acceptable.
     */
    void cancel_order(int id) {
        auto it = order_index.find(id);
        if (it == order_index.end())
            throw std::invalid_argument("Order not found: " + std::to_string(id));

        char   side  = it->second.first;
        double price = it->second.second;

        auto& book = (side == 'B') ? bids : asks;
        auto level_it = book.find(price);
        if (level_it != book.end()) {
            auto& dq = level_it->second;
            for (auto oit = dq.begin(); oit != dq.end(); ++oit) {
                if (oit->id == id) {
                    dq.erase(oit);
                    break;
                }
            }
            // Clean up empty price levels to keep the book compact
            if (dq.empty()) book.erase(level_it);
        }

        order_index.erase(it);
    }

    /*
     * get_best_bid() / get_best_ask()
     *
     * O(1): map.rbegin() / map.begin() give the extreme prices directly.
     * Returns NaN if the side is empty (book is one-sided).
     */
    double get_best_bid() const {
        if (bids.empty()) return std::numeric_limits<double>::quiet_NaN();
        return bids.rbegin()->first;
    }

    double get_best_ask() const {
        if (asks.empty()) return std::numeric_limits<double>::quiet_NaN();
        return asks.begin()->first;
    }

    double get_spread() const {
        return get_best_ask() - get_best_bid();
    }

    /*
     * match_market_order(side, qty) -> vector<Fill>
     *
     * Executes a market order against resting limit orders using price-time
     * priority. Walks through book levels until qty is fully filled or the
     * book is exhausted.
     *
     * side: 'B' = market buy (matches against asks, ascending price walk)
     *       'S' = market sell (matches against bids, descending price walk)
     *
     * Returns a vector of (price, qty) fills. Multiple fills occur when the
     * order walks through multiple price levels or multiple orders at a level.
     *
     * If the book runs out of liquidity, fills the available quantity and
     * returns. The caller must handle partial fills.
     */
    std::vector<Fill> match_market_order(char side, int qty) {
        std::vector<Fill> fills;
        int remaining = qty;

        if (side == 'B') {
            // Buy: match against asks, walk ascending (lowest ask first)
            auto it = asks.begin();
            while (remaining > 0 && it != asks.end()) {
                auto& dq = it->second;
                while (remaining > 0 && !dq.empty()) {
                    Order& top = dq.front();
                    int filled = std::min(remaining, top.quantity);
                    fills.push_back({top.price, filled});
                    top.quantity -= filled;
                    remaining   -= filled;
                    if (top.quantity == 0) {
                        order_index.erase(top.id);
                        dq.pop_front();
                    }
                }
                auto next = std::next(it);
                if (dq.empty()) asks.erase(it);
                it = next;
            }
        } else {
            // Sell: match against bids, walk descending (highest bid first)
            auto it = bids.rbegin();
            while (remaining > 0 && it != bids.rend()) {
                auto& dq = it->second;
                while (remaining > 0 && !dq.empty()) {
                    Order& top = dq.front();
                    int filled = std::min(remaining, top.quantity);
                    fills.push_back({top.price, filled});
                    top.quantity -= filled;
                    remaining   -= filled;
                    if (top.quantity == 0) {
                        order_index.erase(top.id);
                        dq.pop_front();
                    }
                }
                // Erase empty levels; rbegin() invalidates after erase, restart
                if (dq.empty()) {
                    it = decltype(it)(bids.erase(std::next(it).base()));
                } else {
                    ++it;
                }
            }
        }

        return fills;
    }

    /*
     * price_impact(side, qty) -> double
     *
     * Computes the volume-weighted average fill price for a hypothetical
     * market order of size qty WITHOUT modifying the book.
     *
     * Used by ExecutionSimulator to calculate market impact for position
     * sizing and cost estimation. The simulator calls this before submitting
     * the real order to quantify how much slippage will occur.
     *
     * Returns NaN if the book has no liquidity on the relevant side.
     */
    double price_impact(char side, int qty) const {
        int remaining = qty;
        double notional = 0.0;
        int filled = 0;

        if (side == 'B') {
            for (auto it = asks.begin(); it != asks.end() && remaining > 0; ++it) {
                for (const auto& o : it->second) {
                    if (remaining <= 0) break;
                    int f = std::min(remaining, o.quantity);
                    notional  += f * o.price;
                    filled    += f;
                    remaining -= f;
                }
            }
        } else {
            for (auto it = bids.rbegin(); it != bids.rend() && remaining > 0; ++it) {
                for (const auto& o : it->second) {
                    if (remaining <= 0) break;
                    int f = std::min(remaining, o.quantity);
                    notional  += f * o.price;
                    filled    += f;
                    remaining -= f;
                }
            }
        }

        if (filled == 0) return std::numeric_limits<double>::quiet_NaN();
        return notional / filled;   // VWAP of available liquidity
    }

    // Convenience: number of resting orders on each side
    int bid_depth() const {
        int n = 0;
        for (auto& [p, dq] : bids) n += (int)dq.size();
        return n;
    }

    int ask_depth() const {
        int n = 0;
        for (auto& [p, dq] : asks) n += (int)dq.size();
        return n;
    }

private:
    // Bid side: sorted ascending, best bid = rbegin()
    std::map<double, std::deque<Order>> bids;
    // Ask side: sorted ascending, best ask = begin()
    std::map<double, std::deque<Order>> asks;
    // order_id → (side, price) for O(1) cancel lookup
    std::unordered_map<int, std::pair<char, double>> order_index;
};

// ---------------------------------------------------------------------------
// pybind11 module
//
// Exposing LimitOrderBook to Python makes this C++ component load-bearing:
// ExecutionSimulator imports this module and calls match_market_order() and
// price_impact() on every fill, so the C++ code sits in the actual hot path.
// ---------------------------------------------------------------------------

PYBIND11_MODULE(orderbook, m) {
    m.doc() = "Limit Order Book — C++ implementation with pybind11 bindings";

    py::class_<Fill>(m, "Fill")
        .def_readonly("price",    &Fill::price)
        .def_readonly("quantity", &Fill::quantity)
        .def("__repr__", [](const Fill& f) {
            return "Fill(price=" + std::to_string(f.price) +
                   ", qty="    + std::to_string(f.quantity) + ")";
        });

    py::class_<LimitOrderBook>(m, "LimitOrderBook")
        .def(py::init<>())
        .def("add_order",          &LimitOrderBook::add_order,
             py::arg("id"), py::arg("side"), py::arg("price"), py::arg("qty"))
        .def("cancel_order",       &LimitOrderBook::cancel_order,   py::arg("id"))
        .def("get_best_bid",       &LimitOrderBook::get_best_bid)
        .def("get_best_ask",       &LimitOrderBook::get_best_ask)
        .def("get_spread",         &LimitOrderBook::get_spread)
        .def("match_market_order", &LimitOrderBook::match_market_order,
             py::arg("side"), py::arg("qty"))
        .def("price_impact",       &LimitOrderBook::price_impact,
             py::arg("side"), py::arg("qty"))
        .def("bid_depth",          &LimitOrderBook::bid_depth)
        .def("ask_depth",          &LimitOrderBook::ask_depth);
}
