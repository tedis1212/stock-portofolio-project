"""Tests for models/ (baselines, LightGBM, registry)."""

from __future__ import annotations

import pytest

TODO = pytest.mark.skip(reason="TODO: implement, then remove this marker")


@TODO
def test_zero_model_predicts_zeros() -> None:
    """Assert predictions are all 0.0 and share the index of X."""


@TODO
def test_historical_mean_uses_only_lookback() -> None:
    """Build a tiny panel where ticker A's target is 1.0 for old dates and 0.0
    for the most recent ``lookback_days`` dates. Assert the prediction is 0.0.
    """


@TODO
def test_lightgbm_fit_predict_shapes(synthetic_prices) -> None:
    """Build the feature matrix from ``synthetic_prices``, fit with small params
    (``n_estimators=10``), assert ``predict(X_live)`` has len == n tickers and no NaN.
    """


@TODO
def test_every_registered_model_satisfies_protocol() -> None:
    """For each name in ``MODEL_REGISTRY``: ``isinstance(get_model(name),
    ReturnForecaster)`` is True. Also ``get_model("nope")`` raises KeyError.
    """
