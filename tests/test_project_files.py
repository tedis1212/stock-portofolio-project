"""Sanity checks on non-Python project files (complete, these run from day 1).

They guarantee that config.yaml always parses and that the SQL schema stays
portable (runs on SQLite, which the other DB tests rely on).
"""

from __future__ import annotations

import sqlite3

import yaml

from portfolio_opt.config import DEFAULT_CONFIG_PATH, SQL_DIR, ProjectConfig


def test_config_yaml_matches_schema() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    config = ProjectConfig.model_validate(raw)
    assert config.models.active in config.models.candidates
    assert config.optimisation.max_weight * len(config.universe.tickers) >= 1


def test_schema_and_views_apply_on_sqlite() -> None:
    conn = sqlite3.connect(":memory:")
    for name in ["001_tables.sql", "002_views.sql"]:
        conn.executescript((SQL_DIR / name).read_text(encoding="utf-8"))
    # Applying twice must also work (idempotent schema).
    for name in ["001_tables.sql", "002_views.sql"]:
        conn.executescript((SQL_DIR / name).read_text(encoding="utf-8"))

    objects = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    expected = {
        "prices",
        "model_runs",
        "predictions",
        "portfolio_weights",
        "v_latest_weights",
        "v_daily_returns",
        "v_prediction_accuracy",
        "v_portfolio_daily_returns",
    }
    assert expected <= objects


def test_portfolio_returns_view_uses_next_day_return() -> None:
    """Weights set on day 1 must earn day 2's return (no look-ahead in the view)."""
    conn = sqlite3.connect(":memory:")
    for name in ["001_tables.sql", "002_views.sql"]:
        conn.executescript((SQL_DIR / name).read_text(encoding="utf-8"))
    conn.executemany(
        "INSERT INTO prices (date, ticker, adj_close) VALUES (?, ?, ?)",
        [
            ("2024-01-01", "AAA", 100.0),
            ("2024-01-02", "AAA", 110.0),  # +10% on day 2
            ("2024-01-03", "AAA", 99.0),  # -10% on day 3
        ],
    )
    conn.execute(
        "INSERT INTO portfolio_weights (as_of_date, ticker, strategy, weight) "
        "VALUES ('2024-01-01', 'AAA', 'equal_weight', 1.0)"
    )
    rows = conn.execute("SELECT date, portfolio_return FROM v_portfolio_daily_returns").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "2024-01-02"
    assert abs(rows[0][1] - 0.10) < 1e-12
