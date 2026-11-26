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

from datetime import date
from typing import Any

from sqlalchemy import Engine

from portfolio_opt.config import ProjectConfig

STRATEGY_MEAN_VARIANCE = "mean_variance"
STRATEGY_EQUAL_WEIGHT = "equal_weight"


def get_git_sha() -> str | None:
    """Commit SHA of the code being run (stored in ``model_runs.git_sha``).

    Steps:
        1. In GitHub Actions the env var ``GITHUB_SHA`` is set: return it.
        2. Otherwise try ``subprocess.run(["git", "rev-parse", "HEAD"], ...)``.
        3. Return ``None`` if both fail (never crash the pipeline over this).
    """
    raise NotImplementedError


def next_business_day(as_of: date, horizon: int) -> date:
    """Target date of a forecast: ``as_of`` + ``horizon`` business days.

    Steps:
        1. ``(pd.Timestamp(as_of) + pd.offsets.BDay(horizon)).date()``.

    Pitfalls:
        - BDay ignores exchange holidays, so ~2% of target dates fall on a
          holiday and won't match a price row in v_prediction_accuracy.
          Acceptable for the MVP; v2: use ``pandas_market_calendars`` (XNYS).
    """
    raise NotImplementedError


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
    raise NotImplementedError


def main() -> None:
    """CLI entry point used by GitHub Actions.

    Steps:
        1. ``configure_logging()``; ``config = load_config()``; ``engine = get_engine()``.
        2. ``summary = run_daily(engine, config)``; log it.
        3. On ANY exception: log it with ``logger.exception`` and ``sys.exit(1)``,
           so the GitHub Actions run shows as FAILED (and GitHub emails you).
    """
    raise NotImplementedError


if __name__ == "__main__":
    main()
