"""
data/pipeline.py

Data ingestion module for the statistical arbitrage engine.

Downloads daily adjusted OHLCV from Alpaca, cleans and validates it,
stores it in a local SQLite database, and exposes get_prices().

Design decisions:
- Adjusted prices (Adjustment.ALL): Alpaca back-adjusts for splits and
  dividends. This makes returns comparable across corporate actions.
  Never compute returns on unadjusted prices.

- Storage: SQLite with a single ohlcv table keyed on (symbol, date).
  INSERT OR REPLACE handles resumability — re-running is idempotent.
  Flat CSVs would be simpler but make multi-symbol date-range queries
  painful and slow.

- Resumability: before downloading a symbol, we check the last stored
  date on disk and only fetch the missing tail. If the process is killed
  mid-run, re-running picks up from where it left off.

- Rate limiting: Alpaca allows ~200 req/min for historical data. We sleep
  0.35s between symbols (safe floor) and retry with exponential backoff
  on 429 responses.

- Universe: a fixed list of large-caps with uninterrupted trading history
  since before 2010. KNOWN LIMITATION: this universe was selected using
  today's information (survivorship bias). Companies that were in the
  S&P 500 in 2010 but later went bankrupt or delisted are excluded.
  Point-in-time constituent data is not available on Alpaca's free tier.
  Results should be interpreted with this limitation in mind.
"""

import os
import time
import sqlite3
import logging
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------

# Large-caps with continuous trading history since before 2010.
# Pre-2010 IPOs, no bankruptcies, all currently active.
# SURVIVORSHIP BIAS NOTE: this list is constructed with hindsight.
# A production system would use point-in-time S&P constituent data.
UNIVERSE: list[str] = sorted({
    "AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "BAC", "WFC", "C",
    "GS", "MS", "XOM", "CVX", "COP", "SLB", "JNJ", "PFE", "MRK",
    "ABT", "UNH", "WMT", "HD", "TGT", "COST", "KO", "PEP",
    "PG", "CL", "MO", "PM", "GE", "MMM", "HON", "CAT", "DE", "BA",
    "LMT", "RTX", "NOC", "UPS", "FDX", "T", "VZ", "CMCSA", "DIS",
    "INTC", "QCOM", "TXN", "AMAT", "IBM", "ORCL", "CSCO", "EMR",
    "ETN", "ITW", "USB", "PNC", "COF", "AXP", "BK", "MET", "PRU",
    "ALL", "TRV", "CB", "SO", "DUK", "NEE", "D", "EXC", "AEP",
    "NEM", "FCX", "NUE", "DD", "DOW", "LYB", "APD", "ECL",
    "MDT", "BSX", "SYK", "BAX", "DHR", "TMO", "MCK",
})

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

DB_PATH = Path(__file__).parent / "ohlcv.db"


def _get_conn() -> sqlite3.Connection:
    """Open a database connection and ensure the ohlcv table exists."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ohlcv (
            symbol  TEXT NOT NULL,
            date    TEXT NOT NULL,
            open    REAL NOT NULL,
            high    REAL NOT NULL,
            low     REAL NOT NULL,
            close   REAL NOT NULL,
            volume  REAL NOT NULL,
            PRIMARY KEY (symbol, date)
        )
    """)
    conn.commit()
    return conn


def _store(df: pd.DataFrame, symbol: str) -> None:
    """
    Upsert cleaned OHLCV rows for one symbol into the database.
    INSERT OR REPLACE makes this idempotent — safe to call multiple times.
    """
    if df.empty:
        return

    rows = [
        (symbol, str(idx.date()), row.open, row.high, row.low, row.close, row.volume)
        for idx, row in df.iterrows()
    ]

    conn = _get_conn()
    conn.executemany(
        "INSERT OR REPLACE INTO ohlcv (symbol, date, open, high, low, close, volume) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


def _load(symbol: str, start: str, end: str) -> pd.DataFrame:
    """
    Load stored OHLCV rows for one symbol and date range.
    Returns an empty DataFrame if no data is found.
    """
    conn = _get_conn()
    df = pd.read_sql(
        "SELECT date, open, high, low, close, volume FROM ohlcv "
        "WHERE symbol = ? AND date >= ? AND date <= ? ORDER BY date",
        conn,
        params=(symbol, start, end),
    )
    conn.close()

    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    return df


def _last_stored_date(symbol: str) -> Optional[str]:
    """Return the most recent stored date for a symbol, or None."""
    conn = _get_conn()
    cur = conn.execute(
        "SELECT MAX(date) FROM ohlcv WHERE symbol = ?", (symbol,)
    )
    row = cur.fetchone()
    conn.close()
    return row[0] if row and row[0] else None


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean a raw OHLCV DataFrame. All column names must be lowercase.
    Returns a cleaned copy. Documents every decision.

    Step 1 — Drop NaN rows:
        A bar with any missing field is unusable for signal computation.
        Better to have a gap in the series than a corrupt value that
        silently propagates into returns or z-scores.

    Step 2 — Drop zero-volume days:
        Volume = 0 means no trades occurred. This is a data error or an
        exchange holiday specific to this symbol. A real trading day always
        has nonzero volume. We do NOT forward-fill these — that would be
        look-ahead bias (using a stale price as if it were today's price).

    Step 3 — Drop zero-open days:
        Open = 0 means no opening auction occurred. Same signal as zero
        volume; belt-and-suspenders check.

    Step 4 — Drop structurally invalid OHLC bars:
        high < low is physically impossible — indicates data corruption.
        close outside [low, high] is also impossible in real market data.
        These bars cannot be repaired; we drop them.

    Step 5 — Drop statistical return outliers:
        Returns more than 5σ from the 30-day rolling mean are flagged as
        suspect. The 5σ threshold is deliberately wide — we want to catch
        data errors (e.g. a typo producing a 90% move) without clipping
        genuine extreme moves like post-earnings gaps or circuit-breaker
        events. Rows in the rolling warmup window (first 30 bars) are kept
        because we can't compute a rolling stat for them — we trust the
        structural checks above to catch bad data in that period.
    """
    df = df.copy()

    # Step 1: drop any row with a NaN in any OHLCV column
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])

    # Step 2: zero volume → no trades, treat as missing day
    df = df[df["volume"] > 0]

    # Step 3: zero open → no opening auction
    df = df[df["open"] > 0]

    # Step 4: structurally invalid OHLC relationships
    df = df[df["high"] >= df["low"]]
    df = df[(df["close"] >= df["low"]) & (df["close"] <= df["high"])]

    # Step 5: statistical outliers on close returns (5σ rolling threshold)
    returns = df["close"].pct_change()
    roll_mean = returns.rolling(window=30, min_periods=30).mean()
    roll_std = returns.rolling(window=30, min_periods=30).std()
    z = (returns - roll_mean) / roll_std
    # Rows where z is NaN (warmup period) pass through; only flag z > 5σ
    df = df[z.abs().fillna(0) <= 5]

    return df


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _make_client():
    """Build an Alpaca StockHistoricalDataClient from environment variables."""
    try:
        from alpaca.data.historical import StockHistoricalDataClient
    except ImportError:
        raise ImportError("Install alpaca-py: pip install alpaca-py")

    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    if not api_key or not secret_key:
        raise EnvironmentError(
            "Set ALPACA_API_KEY and ALPACA_SECRET_KEY in your environment or .env file."
        )
    return StockHistoricalDataClient(api_key, secret_key)


def _download_symbol(
    symbol: str,
    start: date,
    end: date,
    client,
    max_retries: int = 5,
) -> pd.DataFrame:
    """
    Download daily adjusted OHLCV bars for one symbol from Alpaca.

    Retries with exponential backoff on rate-limit (429) errors.
    Returns a cleaned DataFrame indexed by date, or empty DataFrame on failure.
    """
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.data.enums import Adjustment

    delay = 1.0
    for attempt in range(max_retries):
        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Day,
                start=datetime.combine(start, datetime.min.time()),
                end=datetime.combine(end, datetime.min.time()),
                adjustment=Adjustment.ALL,  # back-adjust for splits + dividends
            )
            bars = client.get_stock_bars(request)
            df = bars.df

            if df.empty:
                logger.warning(f"{symbol}: no data returned from Alpaca")
                return pd.DataFrame()

            # alpaca-py returns a MultiIndex (symbol, timestamp) for multi-symbol
            # requests, and sometimes for single-symbol too. Normalize.
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(symbol, level="symbol")

            # Normalize index to date-only (drop intraday time component)
            df.index = pd.to_datetime(df.index).normalize()
            df.index.name = "date"

            # Select and rename to our standard lowercase names
            df = df.rename(columns=str.lower)
            df = df[["open", "high", "low", "close", "volume"]]

            return clean_ohlcv(df)

        except Exception as e:
            msg = str(e)
            if "429" in msg or "rate limit" in msg.lower():
                logger.warning(
                    f"{symbol}: rate limited (attempt {attempt + 1}), "
                    f"retrying in {delay:.1f}s"
                )
                time.sleep(delay)
                delay *= 2
            else:
                logger.error(f"{symbol}: download failed — {e}")
                return pd.DataFrame()

    logger.error(f"{symbol}: exhausted {max_retries} retries, skipping")
    return pd.DataFrame()


def download_universe(
    symbols: list[str],
    start: Union[str, date],
    end: Union[str, date],
    inter_symbol_delay: float = 0.35,
) -> None:
    """
    Download and store OHLCV data for a list of symbols.

    Resumable: for each symbol, checks what date is already on disk and
    only downloads the missing tail. Safe to interrupt and re-run.

    inter_symbol_delay: seconds to sleep between symbols. 0.35s keeps us
    safely under Alpaca's ~200 req/min limit with a buffer for retries.
    """
    if isinstance(start, str):
        start = date.fromisoformat(start)
    if isinstance(end, str):
        end = date.fromisoformat(end)

    client = _make_client()
    total = len(symbols)

    for i, symbol in enumerate(symbols, 1):
        last = _last_stored_date(symbol)

        if last is not None:
            fetch_start = date.fromisoformat(last) + timedelta(days=1)
            if fetch_start > end:
                logger.info(f"[{i}/{total}] {symbol}: already up to date")
                continue
        else:
            fetch_start = start

        logger.info(f"[{i}/{total}] {symbol}: fetching {fetch_start} → {end}")
        df = _download_symbol(symbol, fetch_start, end, client)

        if not df.empty:
            _store(df, symbol)
            logger.info(f"[{i}/{total}] {symbol}: stored {len(df)} rows")
        else:
            logger.warning(f"[{i}/{total}] {symbol}: nothing stored")

        time.sleep(inter_symbol_delay)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_prices(
    symbols: list[str],
    start_date: Union[str, date],
    end_date: Union[str, date],
) -> pd.DataFrame:
    """
    Return a DataFrame of daily adjusted close prices.

    Shape:   (trading_days, len(symbols))
    Index:   pd.DatetimeIndex of trading dates
    Columns: symbol strings
    Values:  adjusted close prices (NaN if no data for that symbol on that date)

    Only dates where at least one symbol has data appear in the index —
    weekends and market holidays are excluded automatically.

    You must call download_universe() first to populate the local database.
    """
    start_str = start_date.isoformat() if isinstance(start_date, date) else start_date
    end_str = end_date.isoformat() if isinstance(end_date, date) else end_date

    series = {}
    for symbol in symbols:
        df = _load(symbol, start_str, end_str)
        if not df.empty:
            series[symbol] = df["close"]

    if not series:
        logger.warning("get_prices: no data found for any symbol in the requested range")
        return pd.DataFrame()

    prices = pd.DataFrame(series)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    return prices


def get_ohlcv(
    symbol: str,
    start_date: Union[str, date],
    end_date: Union[str, date],
) -> pd.DataFrame:
    """
    Return the full OHLCV DataFrame for a single symbol.

    Shape:   (trading_days, 5)
    Columns: open, high, low, close, volume
    """
    start_str = start_date.isoformat() if isinstance(start_date, date) else start_date
    end_str = end_date.isoformat() if isinstance(end_date, date) else end_date
    return _load(symbol, start_str, end_str)
