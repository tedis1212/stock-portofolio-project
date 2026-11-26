"""Shared pytest fixtures (complete).

Tests never touch Neon or the internet: they use synthetic prices and an
in-memory SQLite database, so CI is fast, free and deterministic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine, create_engine

from portfolio_opt.config import SQL_DIR

TICKERS = ["AAA", "BBB", "CCC"]


@pytest.fixture
def synthetic_prices() -> pd.DataFrame:
    """WIDE prices for 3 fake tickers over 300 business days (seeded random walk)."""
    rng = np.random.default_rng(seed=42)
    dates = pd.bdate_range("2023-01-02", periods=300, name="date")
    daily_returns = rng.normal(loc=0.0005, scale=0.01, size=(len(dates), len(TICKERS)))
    prices = 100 * np.cumprod(1 + daily_returns, axis=0)
    return pd.DataFrame(prices, index=dates, columns=pd.Index(TICKERS, name="ticker"))


@pytest.fixture
def synthetic_prices_long(synthetic_prices: pd.DataFrame) -> pd.DataFrame:
    """Same prices in the LONG format produced by ``data.ingest.fetch_prices``."""
    long = synthetic_prices.stack().rename("adj_close").reset_index()
    long["date"] = long["date"].dt.date
    long["open"] = long["high"] = long["low"] = long["close"] = long["adj_close"]
    long["volume"] = 1_000_000
    return long[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]]


@pytest.fixture
def sqlite_engine() -> Engine:
    """In-memory SQLite DB with the project schema applied.

    Depends on ``db.connection.run_sql_file``: implement that first (Day 1).
    """
    from portfolio_opt.db.connection import run_sql_file

    engine = create_engine("sqlite://")
    for name in ["001_tables.sql", "002_views.sql"]:
        run_sql_file(engine, SQL_DIR / name)
    return engine
