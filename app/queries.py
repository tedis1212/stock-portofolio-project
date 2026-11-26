"""Read-only data access for the dashboard.

Every function returns a DataFrame from one SQL query against the views in
sql/002_views.sql (or the prices table). Results are cached with
``st.cache_data(ttl=3600)``: the data only changes once a day, so this keeps
the app fast and the Neon free tier happy.

Connection string: ``DATABASE_URL_READONLY`` from Streamlit secrets
(``.streamlit/secrets.toml`` locally, App settings -> Secrets on Streamlit Cloud).
"""

from __future__ import annotations

import os
from datetime import date

import pandas as pd
import streamlit as st
from sqlalchemy import Engine, bindparam, create_engine, text

CACHE_TTL_SECONDS = 3600


def _read_url() -> str | None:
    """Streamlit secrets first, then the environment (tests, `export` in a shell)."""
    try:
        url = st.secrets.get("DATABASE_URL_READONLY")
    except Exception:  # no secrets.toml at all -> Streamlit raises instead of returning None
        url = None
    return url or os.environ.get("DATABASE_URL_READONLY")


@st.cache_resource
def get_engine() -> Engine:
    """One shared engine per app process (``cache_resource``, not ``cache_data``).

    Uses the READ-ONLY role (sql/003_readonly_role.sql), never the owner
    credentials: this app is public.
    """
    url = _read_url()
    if not url:
        st.error(
            "Database not configured: set `DATABASE_URL_READONLY` in "
            "`.streamlit/secrets.toml` (locally) or in the app's Secrets (Streamlit Cloud)."
        )
        st.stop()
    return create_engine(url, pool_pre_ping=True)


def _read(sql: str, params: dict | None = None, parse_dates: list[str] | None = None):
    """Run one SELECT and return a DataFrame (date columns parsed to datetime64)."""
    with get_engine().connect() as conn:
        return pd.read_sql(text(sql), conn, params=params, parse_dates=parse_dates)


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_latest_weights() -> pd.DataFrame:
    """Weights from the latest pipeline run: ``as_of_date, ticker, strategy, weight``."""
    return _read(
        "SELECT as_of_date, ticker, strategy, weight FROM v_latest_weights "
        "ORDER BY strategy, weight DESC",
        parse_dates=["as_of_date"],
    )


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_weights_history(strategy: str) -> pd.DataFrame:
    """All historical weights for one strategy: ``as_of_date, ticker, weight``."""
    return _read(
        "SELECT as_of_date, ticker, weight FROM portfolio_weights "
        "WHERE strategy = :strategy ORDER BY as_of_date, ticker",
        params={"strategy": strategy},
        parse_dates=["as_of_date"],
    )


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_tickers() -> list[str]:
    """Every ticker with stored prices (the universe plus the benchmark)."""
    return _read("SELECT DISTINCT ticker FROM prices ORDER BY ticker")["ticker"].tolist()


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_prices(tickers: tuple[str, ...], start: date) -> pd.DataFrame:
    """Adjusted close prices (``date, ticker, adj_close``) for ``tickers`` since ``start``.

    Args:
        tickers: A TUPLE (hashable, so ``st.cache_data`` can use it as a cache key).
        start: First date.
    """
    if not tickers:
        return pd.DataFrame(columns=["date", "ticker", "adj_close"])
    sql = text(
        "SELECT date, ticker, adj_close FROM prices "
        "WHERE ticker IN :tickers AND date >= :start ORDER BY date, ticker"
    ).bindparams(bindparam("tickers", expanding=True))
    with get_engine().connect() as conn:
        return pd.read_sql(
            sql, conn, params={"tickers": list(tickers), "start": start}, parse_dates=["date"]
        )


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_prediction_accuracy() -> pd.DataFrame:
    """``SELECT * FROM v_prediction_accuracy`` (only matured predictions)."""
    return _read(
        "SELECT * FROM v_prediction_accuracy ORDER BY as_of_date, model_name, ticker",
        parse_dates=["as_of_date", "target_date"],
    )


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_portfolio_returns() -> pd.DataFrame:
    """``strategy, date, portfolio_return`` per day.

    Pages compute cumulative return with ``(1 + r).cumprod() - 1`` per strategy.
    """
    return _read(
        "SELECT strategy, date, portfolio_return FROM v_portfolio_daily_returns "
        "ORDER BY date, strategy",
        parse_dates=["date"],
    )


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_last_updated() -> date | None:
    """``MAX(as_of_date)`` of the weights: shown as "Last updated"."""
    with get_engine().connect() as conn:
        value = conn.execute(text("SELECT MAX(as_of_date) FROM portfolio_weights")).scalar()
    return None if value is None else pd.Timestamp(value).date()


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_active_model() -> str | None:
    """Name of the model whose forecasts drove the latest mean-variance weights.

    Follows ``portfolio_weights.run_id`` to ``model_runs`` so the dashboard shows
    what actually ran, not what the config currently says.
    """
    sql = """
        SELECT r.model_name
        FROM portfolio_weights AS w
        JOIN model_runs AS r ON r.run_id = w.run_id
        WHERE w.strategy = 'mean_variance'
          AND w.as_of_date = (SELECT MAX(as_of_date) FROM portfolio_weights)
        LIMIT 1
    """
    with get_engine().connect() as conn:
        return conn.execute(text(sql)).scalar()
