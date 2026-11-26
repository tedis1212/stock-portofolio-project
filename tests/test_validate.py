"""Tests for data/validate.py (synthetic long prices, no network)."""

from __future__ import annotations

import logging
from datetime import timedelta

import pandas as pd
import pytest

from portfolio_opt.data.validate import DataValidationError, validate_prices

TICKERS = ["AAA", "BBB", "CCC"]


@pytest.fixture
def today(synthetic_prices_long: pd.DataFrame):
    """Reference 'today' = one day after the newest synthetic bar (data is fresh)."""
    return max(synthetic_prices_long["date"]) + timedelta(days=1)


def test_valid_prices_pass_unchanged(synthetic_prices_long, today) -> None:
    clean = validate_prices(synthetic_prices_long, TICKERS, today=today)
    expected = synthetic_prices_long.sort_values(["date", "ticker"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(clean, expected)


def test_does_not_mutate_input(synthetic_prices_long, today) -> None:
    before = synthetic_prices_long.copy()
    validate_prices(synthetic_prices_long, TICKERS, today=today)
    pd.testing.assert_frame_equal(synthetic_prices_long, before)


def test_missing_column_raises(synthetic_prices_long, today) -> None:
    with pytest.raises(DataValidationError, match="missing columns.*volume"):
        validate_prices(synthetic_prices_long.drop(columns="volume"), TICKERS, today=today)


def test_missing_ticker_is_named(synthetic_prices_long, today) -> None:
    with pytest.raises(DataValidationError, match="DDD"):
        validate_prices(synthetic_prices_long, [*TICKERS, "DDD"], today=today)


@pytest.mark.parametrize("bad_value", [float("nan"), 0.0, -1.0])
def test_bad_adj_close_names_the_ticker(synthetic_prices_long, today, bad_value) -> None:
    broken = synthetic_prices_long.copy()
    row = broken.index[broken["ticker"] == "BBB"][10]
    broken.loc[row, "adj_close"] = bad_value
    with pytest.raises(DataValidationError, match="BBB") as exc:
        validate_prices(broken, TICKERS, today=today)
    assert "AAA" not in str(exc.value)


def test_stale_data_raises(synthetic_prices_long, today) -> None:
    with pytest.raises(DataValidationError, match="stale"):
        validate_prices(synthetic_prices_long, TICKERS, today=today + timedelta(days=30))


def test_staleness_threshold_is_inclusive(synthetic_prices_long) -> None:
    newest = max(synthetic_prices_long["date"])
    validate_prices(
        synthetic_prices_long, TICKERS, max_staleness_days=5, today=newest + timedelta(5)
    )
    with pytest.raises(DataValidationError, match="stale"):
        validate_prices(
            synthetic_prices_long, TICKERS, max_staleness_days=5, today=newest + timedelta(6)
        )


def test_duplicates_dropped_keeping_last(synthetic_prices_long, today) -> None:
    dup = synthetic_prices_long.iloc[[0]].copy()
    dup["adj_close"] = 999.0
    with_dup = pd.concat([synthetic_prices_long, dup], ignore_index=True)

    clean = validate_prices(with_dup, TICKERS, today=today)

    assert len(clean) == len(synthetic_prices_long)
    first = synthetic_prices_long.iloc[0]
    stored = clean.loc[
        (clean["date"] == first["date"]) & (clean["ticker"] == first["ticker"]), "adj_close"
    ]
    assert stored.item() == 999.0


def test_absurd_move_warns_but_passes(synthetic_prices_long, today, caplog) -> None:
    jumpy = synthetic_prices_long.copy()
    ccc = jumpy.index[jumpy["ticker"] == "CCC"]
    jumpy.loc[ccc[100:], "adj_close"] *= 3  # an unadjusted 3-for-1 split, reversed

    with caplog.at_level(logging.WARNING, logger="portfolio_opt.data.validate"):
        clean = validate_prices(jumpy, TICKERS, today=today)

    assert len(clean) == len(jumpy)
    assert any("CCC" in r.getMessage() and "split" in r.getMessage() for r in caplog.records)
    assert not any("AAA" in r.getMessage() for r in caplog.records)
