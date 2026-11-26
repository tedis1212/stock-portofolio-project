"""Download daily prices from Yahoo Finance and push them into the database."""

from __future__ import annotations

from datetime import date

import pandas as pd
from sqlalchemy import Engine

# Re-download a few days we already have: Yahoo occasionally revises recent
# bars (late corporate actions), and the upsert makes the overlap harmless.
OVERLAP_DAYS = 5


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
    """
    raise NotImplementedError


def incremental_update(engine: Engine, tickers: list[str], default_start: date) -> int:
    """Fetch only the missing days and upsert them (used by the daily pipeline).

    Args:
        engine: Database engine.
        tickers: Tickers to update (universe + benchmark).
        default_start: Start date used when the table is empty (first run).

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
    raise NotImplementedError
