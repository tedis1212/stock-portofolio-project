"""One-off: load the full price history into the database.

Usage (locally, after creating .env and running init_db):
    uv run python -m portfolio_opt.pipelines.backfill

Idempotent: running it twice just upserts the same rows again.
"""

from __future__ import annotations

import logging
from datetime import date

from sqlalchemy import Engine

from portfolio_opt.config import ProjectConfig, load_config
from portfolio_opt.data.ingest import fetch_prices
from portfolio_opt.data.validate import validate_prices
from portfolio_opt.db.connection import get_engine
from portfolio_opt.db.init_db import init_db
from portfolio_opt.db.repository import upsert_prices
from portfolio_opt.logging_setup import configure_logging

logger = logging.getLogger(__name__)


def backfill(engine: Engine, config: ProjectConfig, end: date | None = None) -> int:
    """Download all history from ``config.data.start_date`` and upsert it.

    Args:
        engine: Database engine.
        config: Project config.
        end: Last date (``None`` = today).

    Returns:
        Number of rows upserted.

    Steps:
        1. ``tickers = config.universe.tickers + [config.universe.benchmark]``.
        2. ``df = fetch_prices(tickers, config.data.start_date, end)``.
        3. ``df = validate_prices(df, expected_tickers=tickers)``.
        4. ``return upsert_prices(engine, df)``; log the row count and date range.
    """
    tickers = list(dict.fromkeys([*config.universe.tickers, config.universe.benchmark]))
    df = fetch_prices(tickers, config.data.start_date, end)
    # With an explicit historical `end`, freshness is judged against that date.
    df = validate_prices(df, expected_tickers=tickers, today=end)
    n_rows = upsert_prices(engine, df)
    logger.info(
        "Backfill upserted %d rows for %d tickers (%s -> %s)",
        n_rows,
        len(tickers),
        df["date"].min(),
        df["date"].max(),
    )
    return n_rows


def main() -> None:
    """CLI entry point.

    Steps:
        1. ``configure_logging()``; ``config = load_config()``; ``engine = get_engine()``.
        2. ``init_db(engine)`` (makes sure tables exist).
        3. ``backfill(engine, config)``.
    """
    configure_logging()
    config = load_config()
    engine = get_engine()
    init_db(engine)
    backfill(engine, config)


if __name__ == "__main__":
    main()
