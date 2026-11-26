"""Model comparison (walk-forward CV) and strategy backtest."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from portfolio_opt.config import ProjectConfig
from portfolio_opt.models.base import ReturnForecaster


def evaluate_forecaster(
    model_factory: Callable[[], ReturnForecaster],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
    test_size: int,
    gap: int,
) -> pd.DataFrame:
    """Walk-forward CV of one model.

    Args:
        model_factory: Zero-arg callable returning a NEW untrained model, e.g.
            ``lambda: get_model("lightgbm", params)``.
        X, y: Training PANEL (``split_xy`` output, target known).
        n_splits, test_size, gap: Passed to ``walk_forward_splits`` (gap = horizon).

    Returns:
        DataFrame, one row per fold, columns:
        ``fold, train_end, test_start, test_end, rmse, mae, directional_accuracy, ic``.

    Steps:
        1. ``dates = X.index.get_level_values("date").unique().sort_values()``.
        2. For each ``(train_dates, test_dates)`` from ``walk_forward_splits``:
           a. Select rows with ``X.index.get_level_values("date").isin(...)``.
           b. ``model = model_factory().fit(X_tr, y_tr)``; ``pred = model.predict(X_te)``.
           c. Compute the four metrics from ``evaluation.metrics``.
        3. Return ``pd.DataFrame(rows)``.
    """
    raise NotImplementedError


def compare_models(config: ProjectConfig, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Run ``evaluate_forecaster`` for every model in ``config.models.candidates``.

    Returns:
        One row per model with the MEAN of each metric across folds, sorted by
        IC descending. This table goes into notebook 02, the README and
        ``model_runs.cv_metrics_json``.

    Steps:
        1. For each name: ``factory = lambda: get_model(name, config.models.params.get(name, {}))``
           (beware the late-binding lambda bug in loops: bind ``name=name``).
        2. ``evaluate_forecaster(factory, X, y, config.evaluation.n_splits,
           config.evaluation.test_size_days, config.target.horizon_days)``.
        3. ``.mean(numeric_only=True)`` per model; concat; sort.
    """
    raise NotImplementedError


def backtest_strategy(
    prices: pd.DataFrame,
    config: ProjectConfig,
    rebalance_every: int = 5,
) -> pd.DataFrame:
    """Historical simulation of the full strategy (forecast -> optimise -> hold).

    MVP+1 / v2. The daily pipeline builds a LIVE track record going forward; this
    function answers "how would it have done in the past?" for the README.

    Args:
        prices: WIDE prices.
        config: Project config.
        rebalance_every: Re-optimise every N trading days (= horizon is natural).

    Returns:
        DataFrame indexed by date with columns ``mean_variance`` and
        ``equal_weight``: daily portfolio returns of each strategy.

    Steps:
        1. Build the panel once with ``build_feature_matrix``.
        2. For each rebalance date t (after a warm-up of ~2 years):
           a. Train on rows with date <= t - horizon (their targets are known at t!).
           b. Predict for date t, estimate covariance on returns up to t, optimise.
           c. Hold the weights for the next ``rebalance_every`` days of returns.
        3. Also compute equal-weight returns; compare with ``sharpe_ratio`` and
           ``max_drawdown``.

    Pitfalls:
        - Step 2a is the classic leakage trap: a row dated t-2 has a target
          that ends at t+3, which is unknown at time t.
        - v2: subtract transaction costs, e.g. 10 bps x turnover.
    """
    raise NotImplementedError
