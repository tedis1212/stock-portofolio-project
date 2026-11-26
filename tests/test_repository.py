"""Tests for db/repository.py against in-memory SQLite (``sqlite_engine`` fixture)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
from sqlalchemy import text

from portfolio_opt.db.repository import (
    ModelRun,
    get_last_price_date,
    load_prices,
    save_model_run,
    save_predictions,
    save_weights,
    upsert_prices,
)


def _count(engine, table: str) -> int:
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()


def test_upsert_prices_is_idempotent(sqlite_engine, synthetic_prices_long) -> None:
    """Upserting the same frame twice must not create duplicates."""
    assert upsert_prices(sqlite_engine, synthetic_prices_long) == len(synthetic_prices_long)
    upsert_prices(sqlite_engine, synthetic_prices_long)
    assert _count(sqlite_engine, "prices") == len(synthetic_prices_long)


def test_upsert_prices_empty_frame_is_noop(sqlite_engine, synthetic_prices_long) -> None:
    assert upsert_prices(sqlite_engine, synthetic_prices_long.iloc[0:0]) == 0
    assert _count(sqlite_engine, "prices") == 0


def test_upsert_updates_existing_row(sqlite_engine, synthetic_prices_long) -> None:
    """Upsert, change one adj_close, upsert again; the new value is stored."""
    upsert_prices(sqlite_engine, synthetic_prices_long)

    changed = synthetic_prices_long.copy()
    changed.loc[0, "adj_close"] = 12345.0
    upsert_prices(sqlite_engine, changed)

    row = changed.iloc[0]
    with sqlite_engine.connect() as conn:
        stored = conn.execute(
            text("SELECT adj_close FROM prices WHERE date = :d AND ticker = :t"),
            {"d": row["date"].isoformat(), "t": row["ticker"]},
        ).scalar_one()
    assert stored == 12345.0
    assert _count(sqlite_engine, "prices") == len(synthetic_prices_long)


def test_upsert_stores_nan_as_null(sqlite_engine, synthetic_prices_long) -> None:
    frame = synthetic_prices_long.head(1).copy()
    frame["open"] = float("nan")
    upsert_prices(sqlite_engine, frame)
    with sqlite_engine.connect() as conn:
        assert conn.execute(text("SELECT open FROM prices")).scalar() is None


def test_load_prices_round_trip(sqlite_engine, synthetic_prices, synthetic_prices_long) -> None:
    """Long prices in -> wide prices out, identical to the original wide frame."""
    upsert_prices(sqlite_engine, synthetic_prices_long)
    loaded = load_prices(sqlite_engine)
    pd.testing.assert_frame_equal(loaded, synthetic_prices, check_names=False, check_freq=False)


def test_load_prices_filters_tickers_and_start(sqlite_engine, synthetic_prices_long) -> None:
    upsert_prices(sqlite_engine, synthetic_prices_long)
    loaded = load_prices(sqlite_engine, tickers=["AAA", "CCC"], start=date(2023, 6, 1))
    assert list(loaded.columns) == ["AAA", "CCC"]
    assert loaded.index.min() >= pd.Timestamp("2023-06-01")


def test_load_prices_rejects_unknown_column(sqlite_engine) -> None:
    with pytest.raises(ValueError, match="column must be one of"):
        load_prices(sqlite_engine, column="adj_close; DROP TABLE prices")


def test_get_last_price_date(sqlite_engine, synthetic_prices_long) -> None:
    """Empty table -> None; after upsert -> the max date as a ``datetime.date``."""
    assert get_last_price_date(sqlite_engine) is None

    upsert_prices(sqlite_engine, synthetic_prices_long)
    expected = max(synthetic_prices_long["date"])
    last = get_last_price_date(sqlite_engine)
    assert last == expected
    assert type(last) is date

    assert get_last_price_date(sqlite_engine, ticker="AAA") == expected
    assert get_last_price_date(sqlite_engine, ticker="NOPE") is None


def test_save_weights_round_trip(sqlite_engine) -> None:
    weights = pd.Series({"AAA": 0.5, "BBB": 0.3, "CCC": 0.2})
    assert save_weights(sqlite_engine, weights, date(2024, 1, 2), "equal_weight", None) == 3
    # Re-running the same day is an update, not a duplicate.
    save_weights(sqlite_engine, weights, date(2024, 1, 2), "equal_weight", None)
    assert _count(sqlite_engine, "portfolio_weights") == 3


def test_save_weights_rejects_invalid_portfolio(sqlite_engine) -> None:
    """Weights summing to 0.9 -> exception and nothing written."""
    weights = pd.Series({"AAA": 0.5, "BBB": 0.3, "CCC": 0.1})
    with pytest.raises(ValueError, match="sum to"):
        save_weights(sqlite_engine, weights, date(2024, 1, 2), "mean_variance", None)
    assert _count(sqlite_engine, "portfolio_weights") == 0


def _model_run(run_id: str = "abc123") -> ModelRun:
    return ModelRun(
        run_id=run_id,
        as_of_date=date(2024, 1, 2),
        model_name="lightgbm",
        git_sha="deadbeef",
        params_json='{"n_estimators": 10}',
        train_start=date(2023, 1, 2),
        train_end=date(2023, 12, 22),
        n_train_rows=750,
        cv_metrics_json='{"ic": 0.03}',
    )


def test_save_model_run_round_trip(sqlite_engine) -> None:
    save_model_run(sqlite_engine, _model_run())

    with sqlite_engine.connect() as conn:
        row = conn.execute(text("SELECT * FROM model_runs")).mappings().one()
    assert row["run_id"] == "abc123"
    assert row["model_name"] == "lightgbm"
    assert str(row["as_of_date"]) == "2024-01-02"
    assert str(row["train_end"]) == "2023-12-22"
    assert row["n_train_rows"] == 750
    assert row["created_at"] is not None  # column DEFAULT applied


def test_save_model_run_duplicate_run_id_fails(sqlite_engine) -> None:
    save_model_run(sqlite_engine, _model_run())
    with pytest.raises(Exception, match="UNIQUE"):
        save_model_run(sqlite_engine, _model_run())


def _predictions(value: float, run_id: str = "abc123") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "as_of_date": [date(2024, 1, 2)] * 2,
            "target_date": [date(2024, 1, 9)] * 2,
            "ticker": ["AAA", "BBB"],
            "model_name": ["lightgbm"] * 2,
            "predicted_return": [value, -value],
            "run_id": [run_id] * 2,
        }
    )


def test_save_predictions_is_idempotent_upsert(sqlite_engine) -> None:
    save_model_run(sqlite_engine, _model_run())
    assert save_predictions(sqlite_engine, _predictions(0.01)) == 2
    save_predictions(sqlite_engine, _predictions(0.02))

    assert _count(sqlite_engine, "predictions") == 2
    with sqlite_engine.connect() as conn:
        stored = conn.execute(
            text("SELECT predicted_return FROM predictions WHERE ticker = 'AAA'")
        ).scalar_one()
    assert stored == pytest.approx(0.02)


def test_save_predictions_rejects_nan(sqlite_engine) -> None:
    frame = _predictions(0.01)
    frame.loc[0, "predicted_return"] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        save_predictions(sqlite_engine, frame)
    assert _count(sqlite_engine, "predictions") == 0


def test_save_predictions_empty_frame_is_noop(sqlite_engine) -> None:
    assert save_predictions(sqlite_engine, _predictions(0.01).iloc[0:0]) == 0
