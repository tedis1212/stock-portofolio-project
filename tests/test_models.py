"""Tests for models/ (baselines, LightGBM, registry)."""

from __future__ import annotations

import pandas as pd
import pytest

from portfolio_opt.config import FeatureConfig
from portfolio_opt.features.build_features import build_feature_matrix, split_xy
from portfolio_opt.models.base import ReturnForecaster
from portfolio_opt.models.baselines import HistoricalMeanModel, ZeroReturnModel
from portfolio_opt.models.gbm import LightGBMForecaster
from portfolio_opt.models.registry import MODEL_REGISTRY, get_model

FEATURE_CFG = FeatureConfig(return_lags=[1, 2, 3, 5, 10, 21], rolling_windows=[5, 21, 63])
HORIZON = 5
SMALL_LGBM = {"n_estimators": 10, "num_leaves": 4, "random_state": 0, "verbose": -1}


def _panel_index(n_dates: int, tickers: list[str]) -> pd.MultiIndex:
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    return pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])


@pytest.fixture
def xy_live(synthetic_prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    return split_xy(build_feature_matrix(synthetic_prices, FEATURE_CFG, HORIZON))


# ------------------------------- baselines --------------------------------- #
def test_zero_model_predicts_zeros() -> None:
    X = pd.DataFrame({"f": [1.0, 2.0, 3.0, 4.0]}, index=_panel_index(2, ["A", "B"]))
    model = ZeroReturnModel()

    assert model.fit(X, pd.Series(1.0, index=X.index)) is model
    pred = model.predict(X)
    assert pred.index.equals(X.index)
    assert (pred == 0.0).all()
    assert pred.name == "predicted_return"
    assert model.get_params() == {}


def test_historical_mean_uses_only_lookback() -> None:
    """Ticker A's target is 1.0 on old dates and 0.0 on the last ``lookback`` dates."""
    lookback = 5
    index = _panel_index(20, ["A"])
    X = pd.DataFrame({"f": 0.0}, index=index)
    y = pd.Series(1.0, index=index)
    y.iloc[-lookback:] = 0.0

    model = HistoricalMeanModel(lookback_days=lookback).fit(X, y)
    pred = model.predict(X.iloc[[-1]])

    assert pred.iloc[0] == pytest.approx(0.0)
    assert model.get_params() == {"lookback_days": lookback}


def test_historical_mean_is_per_ticker_and_unseen_ticker_gets_zero() -> None:
    index = _panel_index(4, ["A", "B"])
    X = pd.DataFrame({"f": 0.0}, index=index)
    y = pd.Series([0.01, 0.03] * 4, index=index)  # A always 1%, B always 3%
    model = HistoricalMeanModel(lookback_days=252).fit(X, y)

    X_new = pd.DataFrame({"f": 0.0}, index=_panel_index(1, ["B", "A", "NEW"]))
    pred = model.predict(X_new)

    assert pred.index.equals(X_new.index)
    assert pred.tolist() == pytest.approx([0.03, 0.01, 0.0])


def test_historical_mean_predict_before_fit_raises() -> None:
    X = pd.DataFrame({"f": [0.0]}, index=_panel_index(1, ["A"]))
    with pytest.raises(RuntimeError):
        HistoricalMeanModel().predict(X)


# -------------------------------- LightGBM --------------------------------- #
def test_lightgbm_fit_predict_shapes(
    synthetic_prices: pd.DataFrame, xy_live: tuple[pd.DataFrame, pd.Series, pd.DataFrame]
) -> None:
    X, y, X_live = xy_live
    pred = LightGBMForecaster(**SMALL_LGBM).fit(X, y).predict(X_live)

    assert len(pred) == synthetic_prices.shape[1]
    assert pred.index.equals(X_live.index)
    assert pred.notna().all()


def test_lightgbm_predict_is_robust_to_column_order(
    xy_live: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    X, y, X_live = xy_live
    model = LightGBMForecaster(**SMALL_LGBM).fit(X, y)

    shuffled = X_live[list(reversed(X_live.columns))]
    pd.testing.assert_series_equal(model.predict(shuffled), model.predict(X_live))


def test_lightgbm_feature_importances_sorted(
    xy_live: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    X, y, _ = xy_live
    model = LightGBMForecaster(**SMALL_LGBM).fit(X, y)
    importances = model.feature_importances()

    assert set(importances.index) == set(X.columns)
    assert importances.is_monotonic_decreasing
    assert model.get_params() == SMALL_LGBM


def test_lightgbm_predict_before_fit_raises() -> None:
    X = pd.DataFrame({"f": [0.0]}, index=_panel_index(1, ["A"]))
    with pytest.raises(RuntimeError):
        LightGBMForecaster().predict(X)


# -------------------------------- registry --------------------------------- #
def test_every_registered_model_satisfies_protocol() -> None:
    for name in MODEL_REGISTRY:
        model = get_model(name)
        assert isinstance(model, ReturnForecaster)
        assert model.name == name

    with pytest.raises(KeyError, match="lightgbm"):  # message lists the valid names
        get_model("nope")


def test_get_model_returns_fresh_instance_with_params() -> None:
    first = get_model("historical_mean", {"lookback_days": 10})
    second = get_model("historical_mean", {"lookback_days": 10})

    assert first is not second
    assert first.get_params() == {"lookback_days": 10}
