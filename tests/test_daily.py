"""Tests for pipelines/daily.py: mocked ingest, real SQLite schema, real models."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest
from sqlalchemy import text

from portfolio_opt.config import ProjectConfig
from portfolio_opt.db.repository import upsert_prices
from portfolio_opt.pipelines import daily

TICKERS = ["AAA", "BBB", "CCC"]


@pytest.fixture
def small_config() -> ProjectConfig:
    """Config sized for the 300-day synthetic fixture (3 tickers, short CV)."""
    return ProjectConfig.model_validate(
        {
            "universe": {"tickers": TICKERS, "benchmark": "AAA"},
            "data": {"start_date": "2023-01-02"},
            "features": {"return_lags": [1, 2, 5], "rolling_windows": [5, 21]},
            "target": {"horizon_days": 5},
            "models": {
                "active": "lightgbm",
                "candidates": ["zero_return", "historical_mean", "lightgbm"],
                "params": {
                    "historical_mean": {"lookback_days": 60},
                    "lightgbm": {"n_estimators": 20, "min_child_samples": 10, "verbose": -1},
                },
            },
            "evaluation": {"n_splits": 2, "test_size_days": 20},
            "optimisation": {
                "risk_aversion": 5.0,
                "min_weight": 0.0,
                "max_weight": 0.6,
                "covariance": "ledoit_wolf",
                "covariance_lookback_days": 120,
            },
        }
    )


@pytest.fixture
def fake_ingest(monkeypatch, synthetic_prices_long):
    calls = []

    def fake_incremental_update(engine, tickers, default_start):
        calls.append((list(tickers), default_start))
        return upsert_prices(engine, synthetic_prices_long)

    monkeypatch.setattr(daily, "incremental_update", fake_incremental_update)
    return calls


def _rows(engine, sql: str) -> list[dict]:
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(text(sql)).mappings()]


def test_run_daily_writes_runs_predictions_and_weights(
    sqlite_engine, small_config, fake_ingest, synthetic_prices
) -> None:
    summary = daily.run_daily(sqlite_engine, small_config)

    as_of = synthetic_prices.index.max().date()
    assert summary["as_of_date"] == as_of
    assert summary["target_date"] == daily.next_business_day(as_of, 5)
    assert fake_ingest == [([*TICKERS, "AAA"], date(2023, 1, 2))]

    runs = _rows(sqlite_engine, "SELECT * FROM model_runs")
    assert sorted(r["model_name"] for r in runs) == sorted(small_config.models.candidates)
    lgbm_run = next(r for r in runs if r["model_name"] == "lightgbm")
    assert json.loads(lgbm_run["params_json"])["n_estimators"] == 20
    assert set(json.loads(lgbm_run["cv_metrics_json"])) == {
        "rmse",
        "mae",
        "directional_accuracy",
        "ic",
    }

    preds = _rows(sqlite_engine, "SELECT * FROM predictions")
    assert len(preds) == len(TICKERS) * len(small_config.models.candidates)
    assert {str(p["as_of_date"]) for p in preds} == {as_of.isoformat()}

    weights = pd.DataFrame(_rows(sqlite_engine, "SELECT * FROM portfolio_weights"))
    sums = weights.groupby("strategy")["weight"].sum()
    assert sums.to_dict() == pytest.approx({"mean_variance": 1.0, "equal_weight": 1.0})
    assert weights["weight"].max() <= 0.6 + 1e-9
    mv = weights[weights["strategy"] == "mean_variance"]
    assert set(mv["run_id"]) == {summary["active_run_id"]} == {lgbm_run["run_id"]}
    assert weights.loc[weights["strategy"] == "equal_weight", "run_id"].isna().all()


def test_run_daily_is_idempotent(sqlite_engine, small_config, fake_ingest) -> None:
    daily.run_daily(sqlite_engine, small_config)
    daily.run_daily(sqlite_engine, small_config)

    n_models = len(small_config.models.candidates)
    assert len(_rows(sqlite_engine, "SELECT * FROM predictions")) == len(TICKERS) * n_models
    assert len(_rows(sqlite_engine, "SELECT * FROM portfolio_weights")) == len(TICKERS) * 2


def test_run_daily_writes_nothing_if_optimiser_fails(
    sqlite_engine, small_config, fake_ingest, monkeypatch
) -> None:
    def boom(*args, **kwargs):
        raise ValueError("solver failed")

    monkeypatch.setattr(daily, "mean_variance_weights", boom)
    with pytest.raises(ValueError, match="solver failed"):
        daily.run_daily(sqlite_engine, small_config)

    for table in ["model_runs", "predictions", "portfolio_weights"]:
        assert _rows(sqlite_engine, f"SELECT * FROM {table}") == []


def test_next_business_day_skips_weekend() -> None:
    assert daily.next_business_day(date(2024, 1, 5), 1) == date(2024, 1, 8)  # Fri -> Mon
    assert daily.next_business_day(date(2024, 1, 2), 5) == date(2024, 1, 9)


def test_get_git_sha_prefers_github_env(monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    assert daily.get_git_sha() == "abc123"


def test_get_git_sha_returns_none_when_git_missing(monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_SHA", raising=False)

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(daily.subprocess, "run", no_git)
    assert daily.get_git_sha() is None


def test_main_exits_nonzero_on_failure(monkeypatch) -> None:
    def broken_config():
        raise RuntimeError("bad config")

    monkeypatch.setattr(daily, "configure_logging", lambda: None)
    monkeypatch.setattr(daily, "load_config", broken_config)
    with pytest.raises(SystemExit) as exc:
        daily.main()
    assert exc.value.code == 1
