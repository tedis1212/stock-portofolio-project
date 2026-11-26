"""Tests for evaluation/backtest.py (walk-forward model comparison)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from portfolio_opt.config import EvaluationConfig, load_config
from portfolio_opt.evaluation.backtest import compare_models, evaluate_forecaster
from portfolio_opt.features.build_features import build_feature_matrix, split_xy
from portfolio_opt.models.baselines import ZeroReturnModel

N_SPLITS, TEST_SIZE, GAP = 3, 20, 5
FOLD_COLS = [
    "fold",
    "train_end",
    "test_start",
    "test_end",
    "rmse",
    "mae",
    "directional_accuracy",
    "ic",
]


@pytest.fixture
def config():
    """The real config, with small CV and a tiny LightGBM so tests stay fast."""
    cfg = load_config()
    params = {
        **cfg.models.params,
        "lightgbm": {"n_estimators": 10, "num_leaves": 4, "random_state": 0, "verbose": -1},
    }
    return cfg.model_copy(
        update={
            "evaluation": EvaluationConfig(n_splits=N_SPLITS, test_size_days=TEST_SIZE),
            "models": cfg.models.model_copy(update={"params": params}),
        }
    )


@pytest.fixture
def xy(synthetic_prices: pd.DataFrame, config) -> tuple[pd.DataFrame, pd.Series]:
    panel = build_feature_matrix(synthetic_prices, config.features, config.target.horizon_days)
    X, y, _ = split_xy(panel)
    return X, y


class SpyModel:
    """Records the dates it was trained on; predicts 0."""

    name = "spy"

    def __init__(self, log: list[pd.DatetimeIndex]) -> None:
        self.log = log

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SpyModel:
        self.log.append(X.index.get_level_values("date").unique())
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(0.0, index=X.index, name="predicted_return")

    def get_params(self) -> dict[str, Any]:
        return {}


def test_evaluate_forecaster_one_row_per_fold(xy: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = xy
    folds = evaluate_forecaster(ZeroReturnModel, X, y, N_SPLITS, TEST_SIZE, GAP)

    assert list(folds.columns) == FOLD_COLS
    assert folds["fold"].tolist() == [1, 2, 3]
    assert folds["test_end"].iloc[-1] == X.index.get_level_values("date").max()
    # Zero forecasts: RMSE = root mean square target, never the right sign, no ranking.
    assert folds["directional_accuracy"].eq(0.0).all()
    assert folds["ic"].isna().all()


def test_evaluate_forecaster_never_trains_on_test_or_gap_dates(
    xy: tuple[pd.DataFrame, pd.Series],
) -> None:
    """A fresh model per fold, trained only on dates at least GAP dates before the test."""
    X, y = xy
    seen: list[pd.DatetimeIndex] = []
    folds = evaluate_forecaster(lambda: SpyModel(seen), X, y, N_SPLITS, TEST_SIZE, GAP)

    all_dates = X.index.get_level_values("date").unique().sort_values()
    assert len(seen) == N_SPLITS
    for train_dates, (_, fold) in zip(seen, folds.iterrows(), strict=True):
        assert train_dates.max() == fold["train_end"]
        n_between = all_dates.get_loc(fold["test_start"]) - all_dates.get_loc(train_dates.max())
        assert n_between - 1 == GAP


def test_evaluate_forecaster_rejects_misaligned_xy(xy: tuple[pd.DataFrame, pd.Series]) -> None:
    X, y = xy
    with pytest.raises(ValueError, match="same"):
        evaluate_forecaster(ZeroReturnModel, X, y.iloc[1:], N_SPLITS, TEST_SIZE, GAP)


def test_compare_models_one_row_per_candidate_sorted_by_ic(
    config, xy: tuple[pd.DataFrame, pd.Series]
) -> None:
    X, y = xy
    table = compare_models(config, X, y)

    assert sorted(table.index) == sorted(config.models.candidates)
    assert list(table.columns) == ["rmse", "mae", "directional_accuracy", "ic"]
    ranked = table["ic"].dropna()
    assert ranked.is_monotonic_decreasing
    # zero_return has no IC (constant forecast) and sorts last.
    assert table.index[-1] == "zero_return"
    assert table.loc[["historical_mean", "lightgbm"]].notna().all().all()
