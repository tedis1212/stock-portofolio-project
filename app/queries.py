"""Read-only data access for the dashboard.

Every function returns a DataFrame from one SQL query against the views in
sql/002_views.sql (or the prices table). Results are cached with
``st.cache_data(ttl=3600)``: the data only changes once a day, so this keeps
the app fast and the Neon free tier happy.

Connection string: ``DATABASE_URL_READONLY`` from Streamlit secrets
(``.streamlit/secrets.toml`` locally, App settings -> Secrets on Streamlit Cloud).
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st
from sqlalchemy import Engine


@st.cache_resource
def get_engine() -> Engine:
    """One shared engine per app process (``cache_resource``, not ``cache_data``).

    Steps:
        1. ``url = st.secrets.get("DATABASE_URL_READONLY")``; if missing fall back
           to ``os.environ.get("DATABASE_URL_READONLY")``.
        2. If still missing: ``st.error("Database not configured")`` and ``st.stop()``.
        3. ``return sqlalchemy.create_engine(url, pool_pre_ping=True)``.

    Pitfalls:
        - Use the READ-ONLY role here, never the owner credentials: this app is public.
    """
    raise NotImplementedError


@st.cache_data(ttl=3600)
def load_latest_weights() -> pd.DataFrame:
    """``SELECT * FROM v_latest_weights``.

    Returns:
        Columns ``as_of_date, ticker, strategy, weight``.

    Steps:
        1. ``with get_engine().connect() as conn: return pd.read_sql(text(sql), conn)``.
    """
    raise NotImplementedError


@st.cache_data(ttl=3600)
def load_weights_history(strategy: str) -> pd.DataFrame:
    """All historical weights for one strategy (for a stacked-area chart).

    Steps:
        1. ``SELECT as_of_date, ticker, weight FROM portfolio_weights
           WHERE strategy = :strategy ORDER BY as_of_date`` with
           ``params={"strategy": strategy}`` (bound parameter, never an f-string).
    """
    raise NotImplementedError


@st.cache_data(ttl=3600)
def load_prices(tickers: tuple[str, ...], start: date) -> pd.DataFrame:
    """Adjusted close prices for the selected tickers since ``start``.

    Args:
        tickers: A TUPLE (hashable, so ``st.cache_data`` can use it as a cache key).
        start: First date.

    Steps:
        1. ``SELECT date, ticker, adj_close FROM prices WHERE ticker IN :tickers
           AND date >= :start ORDER BY date`` using
           ``text(sql).bindparams(bindparam("tickers", expanding=True))``.
    """
    raise NotImplementedError


@st.cache_data(ttl=3600)
def load_prediction_accuracy() -> pd.DataFrame:
    """``SELECT * FROM v_prediction_accuracy`` (only matured predictions)."""
    raise NotImplementedError


@st.cache_data(ttl=3600)
def load_portfolio_returns() -> pd.DataFrame:
    """``SELECT * FROM v_portfolio_daily_returns ORDER BY date``.

    Returns:
        Columns ``strategy, date, portfolio_return``. Pages compute cumulative
        return with ``(1 + r).cumprod() - 1`` per strategy.
    """
    raise NotImplementedError


@st.cache_data(ttl=3600)
def load_last_updated() -> date | None:
    """``SELECT MAX(as_of_date) FROM portfolio_weights``: shown as "Last updated"."""
    raise NotImplementedError
