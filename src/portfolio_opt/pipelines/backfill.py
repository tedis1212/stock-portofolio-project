"""One-off: load the full price history into the database.

Usage (locally, after creating .env and running init_db):
    uv run python -m portfolio_opt.pipelines.backfill

Idempotent: running it twice just upserts the same rows again.
"""

from __future__ import annotations

from datetime import date

from sqlalchemy import Engine

from portfolio_opt.config import ProjectConfig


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
    raise NotImplementedError


def main() -> None:
    """CLI entry point.

    Steps:
        1. ``configure_logging()``; ``config = load_config()``; ``engine = get_engine()``.
        2. ``init_db(engine)`` (makes sure tables exist).
        3. ``backfill(engine, config)``.
    """
    raise NotImplementedError


if __name__ == "__main__":
    main()
