"""Known-answer tests for evaluation/metrics.py."""

from __future__ import annotations

import pytest

TODO = pytest.mark.skip(reason="TODO: implement, then remove this marker")


@TODO
def test_rmse_and_mae_known_values() -> None:
    """y_true=[0, 0], y_pred=[3, -4] -> rmse = sqrt(12.5), mae = 3.5."""


@TODO
def test_directional_accuracy() -> None:
    """y_true=[1, -1, 1, -1], y_pred=[2, -2, -2, 2] -> 0.5."""


@TODO
def test_information_coefficient_perfect_ranking() -> None:
    """Panel with 2 dates x 3 tickers where y_pred ranks match y_true -> IC == 1."""


@TODO
def test_max_drawdown() -> None:
    """returns=[0.10, -0.50, 0.20] -> wealth 1.1, 0.55, 0.66 -> max drawdown -0.5."""


@TODO
def test_sharpe_zero_volatility_is_nan() -> None:
    """Constant returns -> std 0 -> NaN (not a ZeroDivisionError / inf)."""
