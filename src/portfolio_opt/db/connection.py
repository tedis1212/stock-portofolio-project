"""Database connection helpers."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from sqlalchemy import Engine, create_engine, text

logger = logging.getLogger(__name__)

# Matches a "-- ..." comment up to the end of the line.
_SQL_COMMENT = re.compile(r"--.*$", flags=re.MULTILINE)


def get_engine(url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine for Neon Postgres (or SQLite in tests).

    Args:
        url: Full SQLAlchemy URL, e.g.
            ``postgresql+psycopg://user:pwd@host/neondb?sslmode=require`` or
            ``sqlite://`` (in-memory, used in tests). If ``None``, read
            ``DATABASE_URL`` via ``portfolio_opt.config.load_secrets()``.

    Returns:
        A SQLAlchemy ``Engine``.

    Raises:
        RuntimeError: If ``url`` is None and DATABASE_URL is not set.

    Notes:
        - ``pool_pre_ping=True`` matters for Neon: the compute autosuspends when
          idle, so pooled connections can go stale.
        - Never log or print ``url``: it contains the password.
    """
    if url is None:
        from portfolio_opt.config import load_secrets

        secrets = load_secrets()
        if secrets.database_url is None:
            raise RuntimeError(
                "DATABASE_URL is not set. Copy .env.example to .env and fill in your Neon "
                "connection string (see docs/SETUP.md, section 2)."
            )
        url = secrets.database_url.get_secret_value()

    engine = create_engine(url, pool_pre_ping=True)
    # repr(engine.url) masks the password, so this is safe to log.
    logger.debug("Created engine for %r", engine.url)
    return engine


def _split_sql(sql: str) -> list[str]:
    """Strip ``--`` comments and split a script into single statements.

    Splitting on ";" is deliberately naive: it would break on a ";" or "--" inside a
    string literal. That is fine for our own schema files, which contain neither.
    """
    without_comments = _SQL_COMMENT.sub("", sql)
    return [stmt.strip() for stmt in without_comments.split(";") if stmt.strip()]


def run_sql_file(engine: Engine, path: Path) -> None:
    """Execute every statement in a ``.sql`` file inside ONE transaction.

    Args:
        engine: Target database engine.
        path: Path to a file such as ``sql/001_tables.sql``.

    ``engine.begin()`` commits on success and rolls back everything on error, so a
    half-applied schema file is impossible. SQLAlchemy's ``text()`` runs one
    statement per call, which is why the file is split first.
    """
    statements = _split_sql(Path(path).read_text(encoding="utf-8"))
    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))
    logger.debug("Executed %d statements from %s", len(statements), Path(path).name)
