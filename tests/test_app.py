"""Smoke tests for the Streamlit dashboard.

Each page is executed headlessly with ``streamlit.testing.v1.AppTest`` against a
SQLite file seeded with the real schema, so a broken query or a chart that
crashes on real-shaped data fails CI instead of the public app.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from sqlalchemy import create_engine, text
from streamlit.testing.v1 import AppTest

from portfolio_opt.config import SQL_DIR
from portfolio_opt.db.connection import run_sql_file
from portfolio_opt.db.repository import upsert_prices

APP_DIR = Path(__file__).resolve().parents[1] / "app"
HOME = str(APP_DIR / "streamlit_app.py")


@pytest.fixture(autouse=True)
def _app_on_path_and_fresh_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    # `streamlit run` puts the entrypoint's folder on sys.path (pages do `from queries import`).
    monkeypatch.syspath_prepend(str(APP_DIR))
    st.cache_data.clear()
    st.cache_resource.clear()


def _make_db(path: Path, prices_long: pd.DataFrame | None) -> str:
    url = f"sqlite:///{path.as_posix()}"
    engine = create_engine(url)
    for name in ["001_tables.sql", "002_views.sql"]:
        run_sql_file(engine, SQL_DIR / name)
    if prices_long is not None:
        upsert_prices(engine, prices_long)
        dates = sorted(prices_long["date"].unique())
        tickers = sorted(prices_long["ticker"].unique())
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO model_runs (run_id, as_of_date, model_name) "
                    "VALUES ('r1', :d, 'lightgbm')"
                ),
                {"d": dates[-1]},
            )
            for as_of in dates[-3:]:  # three rebalances -> the area chart path
                for i, ticker in enumerate(tickers):
                    for strategy, weight, run_id in [
                        ("mean_variance", [0.6, 0.4, 0.0][i], "r1"),
                        ("equal_weight", 1 / len(tickers), None),
                    ]:
                        conn.execute(
                            text("INSERT INTO portfolio_weights VALUES (:d, :t, :s, :w, :r)"),
                            {"d": as_of, "t": ticker, "s": strategy, "w": weight, "r": run_id},
                        )
    engine.dispose()
    return url


def _run(url: str, page: str | None = None) -> AppTest:
    at = AppTest.from_file(HOME, default_timeout=60)
    at.secrets["DATABASE_URL_READONLY"] = url
    at.run()
    if page is not None:
        at.switch_page(page)
        at.run()
    return at


def test_home_page_renders_kpis(tmp_path: Path, synthetic_prices_long: pd.DataFrame) -> None:
    at = _run(_make_db(tmp_path / "app.db", synthetic_prices_long))

    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Assets held"] == "2 / 3"
    assert metrics["Largest position"] == "AAA"
    assert metrics["Active model"] == "lightgbm"


def test_home_page_warns_on_empty_database(tmp_path: Path) -> None:
    at = _run(_make_db(tmp_path / "empty.db", None))

    assert not at.exception
    assert any("No portfolio yet" in w.value for w in at.warning)


def test_portfolio_page_renders_both_strategies(
    tmp_path: Path, synthetic_prices_long: pd.DataFrame
) -> None:
    at = _run(_make_db(tmp_path / "app.db", synthetic_prices_long), "pages/1_Portfolio.py")
    assert not at.exception
    assert len(at.dataframe) == 1

    at.radio[0].set_value("equal_weight").run()
    assert not at.exception
