"""Logging configuration shared by all entry points (pipelines, init_db)."""

from __future__ import annotations

import logging


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger once, at the start of each entry point.

    Args:
        level: Logging level name, e.g. ``"INFO"`` or ``"DEBUG"``.

    Steps:
        1. Call ``logging.basicConfig`` with ``level=level`` and a format like
           ``"%(asctime)s | %(levelname)s | %(name)s | %(message)s"``.
        2. Lower noisy third-party loggers, e.g.
           ``logging.getLogger("yfinance").setLevel(logging.WARNING)``.

    Pitfalls:
        - In library modules, never call basicConfig; just use
          ``logger = logging.getLogger(__name__)``. Only entry points configure.
        - Never log secrets (e.g. the database URL contains the password).
    """
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for noisy in ("yfinance", "urllib3", "peewee", "sqlalchemy.engine"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
