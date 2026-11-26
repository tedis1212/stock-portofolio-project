"""Tests for pipelines/backfill.py: mocked download, real SQLite schema."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import text

from portfolio_opt.config import load_config
from portfolio_opt.pipelines import backfill as backfill_module


def test_backfill_fetches_universe_plus_benchmark_and_is_idempotent(
    monkeypatch, sqlite_engine, synthetic_prices_long
) -> None:
    config = load_config()
    expected_tickers = [*config.universe.tickers, config.universe.benchmark]

    # Rename the 3 synthetic tickers so every configured ticker gets the same fake history.
    frames = []
    for ticker in expected_tickers:
        frame = synthetic_prices_long[synthetic_prices_long["ticker"] == "AAA"].copy()
        frame["ticker"] = ticker
        frames.append(frame)
    fake = pd.concat(frames, ignore_index=True)
    end = max(fake["date"])

    calls = []

    def fake_fetch(tickers, start, end_):
        calls.append((list(tickers), start, end_))
        return fake

    monkeypatch.setattr(backfill_module, "fetch_prices", fake_fetch)

    n = backfill_module.backfill(sqlite_engine, config, end=end)
    backfill_module.backfill(sqlite_engine, config, end=end)  # re-run: no duplicates

    assert n == len(fake)
    assert calls[0] == (expected_tickers, config.data.start_date, end)
    with sqlite_engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM prices")).scalar_one() == len(fake)
        stored = {r[0] for r in conn.execute(text("SELECT DISTINCT ticker FROM prices"))}
    assert stored == set(expected_tickers)
