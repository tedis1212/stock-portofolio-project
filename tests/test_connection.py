"""Tests for db/connection.py and db/init_db.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text

from portfolio_opt.config import Secrets
from portfolio_opt.db import connection
from portfolio_opt.db.connection import get_engine, run_sql_file
from portfolio_opt.db.init_db import init_db


def test_get_engine_with_explicit_url() -> None:
    engine = get_engine("sqlite://")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT 1")).scalar() == 1


def test_get_engine_without_database_url_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ignore any real .env on this machine: pretend no secret is configured.
    monkeypatch.setattr("portfolio_opt.config.load_secrets", lambda: Secrets(_env_file=None))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match=r"\.env\.example"):
        get_engine()


def test_run_sql_file_strips_comments(tmp_path: Path) -> None:
    sql = tmp_path / "x.sql"
    sql.write_text(
        "-- header comment\n"
        "CREATE TABLE t (a INTEGER); -- trailing comment\n"
        "INSERT INTO t (a) VALUES (1);\n"
        "\n;\n",
        encoding="utf-8",
    )
    engine = create_engine("sqlite://")
    run_sql_file(engine, sql)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT a FROM t")).scalar() == 1


def test_run_sql_file_is_one_transaction(tmp_path: Path) -> None:
    """A failing statement rolls back the earlier ones in the same file.

    Uses DML because Python's sqlite3 driver auto-commits DDL (CREATE TABLE);
    Postgres would roll back DDL too.
    """
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE t (a INTEGER)"))

    sql = tmp_path / "bad.sql"
    sql.write_text("INSERT INTO t (a) VALUES (1);\nTHIS IS NOT SQL;\n", encoding="utf-8")
    with pytest.raises(Exception):  # noqa: B017 - driver-specific error type
        run_sql_file(engine, sql)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM t")).scalar() == 0


def test_init_db_is_idempotent() -> None:
    engine = create_engine("sqlite://")
    init_db(engine)
    init_db(engine)
    names = set(inspect(engine).get_table_names()) | set(inspect(engine).get_view_names())
    assert {"prices", "model_runs", "predictions", "portfolio_weights", "v_latest_weights"} <= names


def test_split_sql_keeps_statements_in_order() -> None:
    assert connection._split_sql("SELECT 1; -- c\nSELECT 2;") == ["SELECT 1", "SELECT 2"]
