"""The daily production pipeline, run by .github/workflows/daily.yml after US close.

Usage:
    uv run python -m portfolio_opt.pipelines.daily

Flow (see docs/ARCHITECTURE.md):
    ingest -> load -> features -> [train + CV + predict  for each candidate model]
    -> covariance -> optimise (active model) + equal weight -> save everything

Idempotent: re-running on the same day overwrites that day's predictions and
weights (upserts), so a failed/retried GitHub Actions run is harmless.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import uuid
from datetime import date
from typing import Any

import pandas as pd
from sqlalchemy import Engine

from portfolio_opt.config import PROJECT_ROOT, ProjectConfig, load_config
from portfolio_opt.data.ingest import incremental_update
from portfolio_opt.db.connection import get_engine
from portfolio_opt.db.repository import (
    ModelRun,
    load_prices,
    save_model_run,
    save_predictions,
    save_weights,
)
from portfolio_opt.evaluation.backtest import compare_models
from portfolio_opt.features.build_features import build_feature_matrix, compute_returns, split_xy
from portfolio_opt.logging_setup import configure_logging
from portfolio_opt.models.registry import get_model
from portfolio_opt.optimisation.covariance import estimate_covariance
from portfolio_opt.optimisation.optimiser import (
    equal_weights,
    mean_variance_weights,
    portfolio_stats,
)

logger = logging.getLogger(__name__)

STRATEGY_MEAN_VARIANCE = "mean_variance"
STRATEGY_EQUAL_WEIGHT = "equal_weight"


def get_git_sha() -> str | None:
    """Commit SHA of the code being run (stored in ``model_runs.git_sha``).

    Steps:
        1. In GitHub Actions the env var ``GITHUB_SHA`` is set: return it.
        2. Otherwise try ``subprocess.run(["git", "rev-parse", "HEAD"], ...)``.
        3. Return ``None`` if both fail (never crash the pipeline over this).
    """
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def next_business_day(as_of: date, horizon: int) -> date:
    """Target date of a forecast: ``as_of`` + ``horizon`` business days.

    Steps:
        1. ``(pd.Timestamp(as_of) + pd.offsets.BDay(horizon)).date()``.

    Pitfalls:
        - BDay ignores exchange holidays, so ~2% of target dates fall on a
          holiday and won't match a price row in v_prediction_accuracy.
          Acceptable for the MVP; v2: use ``pandas_market_calendars`` (XNYS).
    """
    return (pd.Timestamp(as_of) + pd.offsets.BDay(horizon)).date()


def run_daily(engine: Engine, config: ProjectConfig) -> dict[str, Any]:
    """Run one full day of the pipeline.

    Args:
        engine: Database engine (writer role).
        config: Project config.

    Returns:
        Summary dict for logging, e.g. ``{"as_of_date", "rows_ingested",
        "weights", "expected_return", "volatility", "cv_metrics"}``.

    Steps:
        1. INGEST: ``incremental_update(engine, tickers + [benchmark], start_date)``.
        2. LOAD: ``prices = load_prices(engine, config.universe.tickers)``.
           ``as_of = prices.index.max().date()`` (last trading day, NOT today:
           the job may run on a holiday).
        3. FEATURES: ``panel = build_feature_matrix(prices, config.features, horizon)``;
           ``X, y, X_live = split_xy(panel)``.
        4. EVALUATE: ``cv = compare_models(config, X, y)`` (one row per candidate).
           Optional speed-up: run CV only on Mondays, reuse otherwise.
        5. For EACH candidate model name:
           a. ``model = get_model(name, params).fit(X, y)``.
           b. ``run_id = uuid.uuid4().hex``; ``save_model_run(engine, ModelRun(...))``
              with git sha, params JSON, train dates, that model's CV metrics JSON.
           c. ``pred = model.predict(X_live)``; build the predictions frame
              (as_of_date, target_date=next_business_day(...), ticker, model_name,
              predicted_return, run_id) and ``save_predictions``.
           d. Remember ``mu`` and ``run_id`` of ``config.models.active``.
        6. RISK: ``cov = estimate_covariance(compute_returns(prices), method,
           lookback, horizon)``.
        7. OPTIMISE: ``w = mean_variance_weights(mu, cov, ...)``;
           ``save_weights(engine, w, as_of, STRATEGY_MEAN_VARIANCE, active_run_id)``.
        8. BENCHMARK: ``save_weights(engine, equal_weights(tickers), as_of,
           STRATEGY_EQUAL_WEIGHT, None)``.
        9. Return the summary (log ``portfolio_stats`` too).

    Pitfalls:
        - ``mu`` from ``predict`` is indexed (date, ticker): drop the date level
          (``mu.droplevel("date")``) before optimising.
        - Do every write AFTER all computation succeeded, so a crash midway
          never leaves half a day in the DB.
    """
    tickers = list(config.universe.tickers)
    horizon = config.target.horizon_days
    opt = config.optimisation

    # 1. INGEST (writes prices only: idempotent upsert, safe to do first).
    rows_ingested = incremental_update(
        engine, [*tickers, config.universe.benchmark], config.data.start_date
    )

    # 2. LOAD
    prices = load_prices(engine, tickers)
    if prices.empty:
        raise RuntimeError("no prices in the database: run pipelines.backfill first")
    as_of = prices.index.max().date()

    # 3. FEATURES
    panel = build_feature_matrix(prices, config.features, horizon)
    X, y, X_live = split_xy(panel)
    live_date = X_live.index.get_level_values("date").max().date()
    live_tickers = set(X_live.index.get_level_values("ticker"))
    if live_date != as_of or live_tickers != set(tickers):
        raise ValueError(
            f"incomplete live features on {as_of}: got date {live_date}, "
            f"missing tickers {sorted(set(tickers) - live_tickers)}"
        )
    row_dates = X.index.get_level_values("date")
    train_start, train_end = row_dates.min().date(), row_dates.max().date()
    target_date = next_business_day(as_of, horizon)
    git_sha = get_git_sha()

    # 4. EVALUATE: walk-forward CV of every candidate.
    cv = compare_models(config, X, y)
    logger.info("Walk-forward CV (mean over folds):\n%s", cv.to_string())

    # 5. TRAIN + PREDICT every candidate (no writes yet).
    runs: list[ModelRun] = []
    prediction_frames: list[pd.DataFrame] = []
    mu: pd.Series | None = None
    active_run_id: str | None = None
    for name in config.models.candidates:
        model = get_model(name, config.models.params.get(name, {})).fit(X, y)
        run_id = uuid.uuid4().hex
        runs.append(
            ModelRun(
                run_id=run_id,
                as_of_date=as_of,
                model_name=name,
                git_sha=git_sha,
                params_json=json.dumps(model.get_params(), sort_keys=True, default=str),
                train_start=train_start,
                train_end=train_end,
                n_train_rows=len(X),
                cv_metrics_json=_metrics_json(cv.loc[name]) if name in cv.index else None,
            )
        )
        pred = model.predict(X_live).droplevel("date")
        if pred.isna().any():
            raise ValueError(f"model {name!r} produced NaN predictions")
        prediction_frames.append(
            pd.DataFrame(
                {
                    "as_of_date": as_of,
                    "target_date": target_date,
                    "ticker": pred.index.astype(str),
                    "model_name": name,
                    "predicted_return": pred.to_numpy(dtype=float),
                    "run_id": run_id,
                }
            )
        )
        if name == config.models.active:
            mu, active_run_id = pred, run_id
    if mu is None:  # load_config guarantees active is a candidate; belt and braces.
        raise ValueError(f"active model {config.models.active!r} was not trained")

    # 6. RISK
    cov = estimate_covariance(
        compute_returns(prices), opt.covariance, opt.covariance_lookback_days, horizon
    )

    # 7-8. OPTIMISE + BENCHMARK
    mv_weights = mean_variance_weights(
        mu, cov, opt.risk_aversion, min_weight=opt.min_weight, max_weight=opt.max_weight
    )
    ew_weights = equal_weights(tickers)
    mv_stats = portfolio_stats(mv_weights, mu, cov)
    ew_stats = portfolio_stats(ew_weights, mu, cov)

    # WRITE: only now that everything above succeeded. model_runs first (FK target).
    for run in runs:
        save_model_run(engine, run)
    n_predictions = save_predictions(engine, pd.concat(prediction_frames, ignore_index=True))
    save_weights(engine, mv_weights, as_of, STRATEGY_MEAN_VARIANCE, active_run_id)
    save_weights(engine, ew_weights, as_of, STRATEGY_EQUAL_WEIGHT, None)

    summary = {
        "as_of_date": as_of,
        "target_date": target_date,
        "rows_ingested": rows_ingested,
        "n_train_rows": len(X),
        "n_predictions": n_predictions,
        "active_model": config.models.active,
        "active_run_id": active_run_id,
        "weights": {t: round(float(w), 4) for t, w in mv_weights.items()},
        "expected_return": mv_stats["expected_return"],
        "volatility": mv_stats["volatility"],
        "ratio": mv_stats["ratio"],
        "equal_weight_stats": ew_stats,
        "cv_metrics": {name: _clean_metrics(row) for name, row in cv.iterrows()},
    }
    logger.info(
        "%s: mean-variance expected %s-day return %.4f, vol %.4f (equal weight %.4f / %.4f)",
        as_of,
        horizon,
        mv_stats["expected_return"],
        mv_stats["volatility"],
        ew_stats["expected_return"],
        ew_stats["volatility"],
    )
    return summary


def _clean_metrics(row: pd.Series) -> dict[str, float | None]:
    """Metric row -> plain dict with NaN as None (NaN is not valid JSON)."""
    return {str(k): None if v is None or math.isnan(float(v)) else float(v) for k, v in row.items()}


def _metrics_json(row: pd.Series) -> str:
    return json.dumps(_clean_metrics(row), sort_keys=True)


def main() -> None:
    """CLI entry point used by GitHub Actions.

    Steps:
        1. ``configure_logging()``; ``config = load_config()``; ``engine = get_engine()``.
        2. ``summary = run_daily(engine, config)``; log it.
        3. On ANY exception: log it with ``logger.exception`` and ``sys.exit(1)``,
           so the GitHub Actions run shows as FAILED (and GitHub emails you).
    """
    configure_logging()
    try:
        config = load_config()
        engine = get_engine()
        summary = run_daily(engine, config)
    except Exception:
        logger.exception("Daily pipeline FAILED")
        sys.exit(1)
    logger.info("Daily pipeline finished: %s", json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
