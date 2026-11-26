"""Create/upgrade the database schema.

Usage:
    uv run python -m portfolio_opt.db.init_db

Safe to run many times: tables use IF NOT EXISTS and views are dropped/recreated.
sql/003_readonly_role.sql is intentionally NOT applied here (run it manually once).
"""

from __future__ import annotations

import logging

from sqlalchemy import Engine

from portfolio_opt.config import SQL_DIR
from portfolio_opt.db.connection import get_engine, run_sql_file
from portfolio_opt.logging_setup import configure_logging

logger = logging.getLogger(__name__)

# Files applied automatically, in order.
SCHEMA_FILES = ["001_tables.sql", "002_views.sql"]


def init_db(engine: Engine) -> None:
    """Apply the schema files in ``SCHEMA_FILES`` to ``engine``, in order."""
    for name in SCHEMA_FILES:
        run_sql_file(engine, SQL_DIR / name)
        logger.info("Applied %s", name)


def main() -> None:
    """CLI entry point: create/upgrade the schema in the DATABASE_URL database."""
    configure_logging()
    engine = get_engine()
    init_db(engine)
    logger.info("Schema ready")


if __name__ == "__main__":
    main()
