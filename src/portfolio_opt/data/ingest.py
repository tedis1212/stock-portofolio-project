"""Download daily prices from Yahoo Finance and push them into the database."""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta

import pandas as pd
import yfinance as yf
from sqlalchemy import Engine

from portfolio_opt.data.validate import validate_prices
from portfolio_opt.db.repository import PRICE_COLUMNS, get_last_price_date, upsert_prices

logger = logging.getLogger(__name__)

# Re-download a few days we already have: Yahoo occasionally revises recent
# bars (late corporate actions), and the upsert makes the overlap harmless.
OVERLAP_DAYS = 5

MAX_ATTEMPTS = 3
RETRY_SLEEP_SECONDS = 5.0

# yfinance column names -> our snake_case schema (db.repository.PRICE_COLUMNS).
_RENAME = {
    "Date": "date",
    "Ticker": "ticker",
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}


def _download(tickers: list[str], start: date, end: date) -> pd.DataFrame:
    """One raw ``yf.download`` call (separate function so tests can mock it)."""
    return yf.download(
        tickers,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),  # yfinance's end is EXCLUSIVE
        auto_adjust=False,  # keep both Close and Adj Close
        progress=False,
        threads=True,
        multi_level_index=True,  # (field, ticker) columns even for a single ticker
    )


def _to_long(raw: pd.DataFrame) -> pd.DataFrame:
    """Reshape yfinance's wide ``(field, ticker)`` frame to our long schema."""
    if raw.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    long = raw.stack(level=1, future_stack=True).reset_index()
    long.columns.name = None
    long = long.rename(columns=_RENAME)
    long = long.dropna(subset=["adj_close"])  # not listed yet / holiday / failed ticker
    long["date"] = pd.to_datetime(long["date"]).dt.date
    long["ticker"] = long["ticker"].astype(str)
    return long[PRICE_COLUMNS].sort_values(["date", "ticker"]).reset_index(drop=True)


def fetch_prices(tickers: list[str], start: date, end: date | None = None) -> pd.DataFrame:
    """Download daily OHLCV bars for several tickers.

    Args:
        tickers: Ticker symbols, e.g. ``["AAPL", "MSFT"]``.
        start: First date (inclusive).
        end: Last date (inclusive). ``None`` = today.

    Returns:
        LONG-format DataFrame with columns
        ``date, ticker, open, high, low, close, adj_close, volume``
        (same as ``db.repository.PRICE_COLUMNS``), sorted by ``date, ticker``.

    Steps:
        1. ``raw = yf.download(tickers, start=start, end=end_plus_one_day,
           auto_adjust=False, progress=False, threads=True)``.
        2. ``raw`` has MultiIndex columns ``(field, ticker)``. Reshape to long with
           ``raw.stack(level=1, future_stack=True).reset_index()``.
        3. Rename columns to snake_case: ``Date->date``, ``Ticker->ticker``,
           ``Open->open``, ..., ``Adj Close->adj_close``, ``Volume->volume``.
        4. Drop rows where ``adj_close`` is NaN (ticker not trading yet / holiday).
        5. Convert ``date`` to ``datetime.date``; sort; reset index.

    Pitfalls:
        - ``end`` in yfinance is EXCLUSIVE, so pass ``end + 1 day``.
        - ``auto_adjust=False`` is required to get both ``Close`` and
          ``Adj Close`` (newer yfinance defaults to True and drops Adj Close).
        - Yahoo sometimes rate-limits; wrap in a small retry loop (3 tries,
          sleep 5s) and raise if it still returns an empty frame.
        - yfinance does not raise when ONE ticker fails: it logs an error and
          returns all-NaN columns for it. So we also retry while some tickers are
          missing; if they are still missing after the last try, we return what we
          have and let ``validate.validate_prices`` fail with the ticker's name.
    """
    end = end or date.today()
    if start > end:
        raise ValueError(f"start {start} is after end {end}")

    df = pd.DataFrame(columns=PRICE_COLUMNS)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        df = _to_long(_download(tickers, start, end))
        missing = sorted(set(tickers) - set(df["ticker"]))
        if not missing:
            break
        logger.warning("Attempt %d/%d: no data for %s", attempt, MAX_ATTEMPTS, ", ".join(missing))
        if attempt < MAX_ATTEMPTS:
            time.sleep(RETRY_SLEEP_SECONDS)

    if df.empty:
        raise RuntimeError(
            f"yfinance returned no prices for {tickers} between {start} and {end} "
            f"after {MAX_ATTEMPTS} attempts (rate-limited, or no trading days in range)"
        )
    logger.info(
        "Fetched %d rows for %d tickers (%s -> %s)",
        len(df),
        df["ticker"].nunique(),
        df["date"].min(),
        df["date"].max(),
    )
    return df


def incremental_update(
    engine: Engine, tickers: list[str], default_start: date, end: date | None = None
) -> int:
    """Fetch only the missing days and upsert them (used by the daily pipeline).

    Args:
        engine: Database engine.
        tickers: Tickers to update (universe + benchmark).
        default_start: Start date used when the table is empty (first run).
        end: Last date to fetch (``None`` = today). Also the reference date for
            the staleness check.

    Returns:
        Number of rows upserted.

    Steps:
        1. ``last = repository.get_last_price_date(engine)``.
        2. ``start = last - OVERLAP_DAYS days`` if ``last`` else ``default_start``.
        3. ``df = fetch_prices(tickers, start)``.
        4. ``df = validate.validate_prices(df, expected_tickers=tickers)``.
        5. ``return repository.upsert_prices(engine, df)``.

    Pitfalls:
        - If a NEW ticker is added to config.yaml, its history is missing from
          ``start``. Handle by checking ``get_last_price_date(engine, ticker)`` per
          ticker and fetching new tickers from ``default_start`` (or simply run
          ``pipelines.backfill`` again: it is idempotent).
    """
    tickers = list(dict.fromkeys(tickers))
    last_dates = {ticker: get_last_price_date(engine, ticker) for ticker in tickers}
    known = {t: d for t, d in last_dates.items() if d is not None}
    new = [t for t, d in last_dates.items() if d is None]

    frames = []
    if known:
        # The ticker furthest behind decides the start, so a lagging one catches up too.
        start = min(known.values()) - timedelta(days=OVERLAP_DAYS)
        frames.append(fetch_prices(list(known), start, end))
    if new:
        logger.info("No history yet for %s: fetching from %s", ", ".join(new), default_start)
        frames.append(fetch_prices(new, default_start, end))

    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    df = validate_prices(df, expected_tickers=tickers, today=end)
    n_rows = upsert_prices(engine, df)
    logger.info(
        "Incremental update upserted %d rows (%s -> %s)", n_rows, df["date"].min(), df["date"].max()
    )
    return n_rows
