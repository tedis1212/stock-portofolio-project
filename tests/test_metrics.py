"""Known-answer tests for evaluation/metrics.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from portfolio_opt.evaluation.metrics import (
    annualised_return,
    directional_accuracy,
    information_coefficient,
    mae,
    max_drawdown,
    rmse,
    sharpe_ratio,
)


def _panel_index(n_dates: int, tickers: list[str]) -> pd.MultiIndex:
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    return pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])


def test_rmse_and_mae_known_values() -> None:
    y_true = pd.Series([0.0, 0.0])
    y_pred = pd.Series([3.0, -4.0])
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(12.5))
    assert mae(y_true, y_pred) == pytest.approx(3.5)


def test_directional_accuracy() -> None:
    y_true = pd.Series([1.0, -1.0, 1.0, -1.0])
    y_pred = pd.Series([2.0, -2.0, -2.0, 2.0])
    assert directional_accuracy(y_true, y_pred) == pytest.approx(0.5)


def test_information_coefficient_perfect_ranking() -> None:
    index = _panel_index(2, ["AAA", "BBB", "CCC"])
    y_true = pd.Series([0.01, 0.02, 0.03, -0.05, 0.00, 0.04], index=index)
    # Different magnitudes, same ORDER within each date -> Spearman = 1.
    y_pred = pd.Series([0.1, 0.5, 0.9, -1.0, 0.2, 0.3], index=index)
    assert information_coefficient(y_true, y_pred) == pytest.approx(1.0)


def test_information_coefficient_reversed_ranking() -> None:
    index = _panel_index(2, ["AAA", "BBB", "CCC"])
    y_true = pd.Series([0.01, 0.02, 0.03, 0.01, 0.02, 0.03], index=index)
    assert information_coefficient(y_true, -y_true) == pytest.approx(-1.0)


def test_information_coefficient_constant_prediction_is_nan() -> None:
    """A constant forecast (ZeroReturnModel) has no ranking: IC is undefined, not 0."""
    index = _panel_index(2, ["AAA", "BBB", "CCC"])
    y_true = pd.Series([0.01, 0.02, 0.03, 0.01, 0.02, 0.03], index=index)
    y_pred = pd.Series(0.0, index=index)
    assert math.isnan(information_coefficient(y_true, y_pred))


def test_information_coefficient_matches_pandas_spearman() -> None:
    """The vectorised implementation equals the naive per-date Spearman mean (with ties)."""
    rng = np.random.default_rng(0)
    index = _panel_index(30, ["A", "B", "C", "D", "E"])
    y_true = pd.Series(rng.normal(size=len(index)), index=index)
    y_pred = pd.Series(rng.integers(0, 3, size=len(index)).astype(float), index=index)

    df = pd.DataFrame({"t": y_true, "p": y_pred})
    naive = df.groupby(level="date").apply(
        lambda g: g["t"].rank().corr(g["p"].rank())  # Spearman = Pearson of ranks
    )
    assert information_coefficient(y_true, y_pred) == pytest.approx(naive.mean())


def test_max_drawdown() -> None:
    returns = pd.Series([0.10, -0.50, 0.20])  # wealth 1.1, 0.55, 0.66
    assert max_drawdown(returns) == pytest.approx(-0.5)


def test_max_drawdown_counts_initial_capital_as_peak() -> None:
    assert max_drawdown(pd.Series([-0.20, 0.10])) == pytest.approx(-0.2)


def test_sharpe_zero_volatility_is_nan() -> None:
    assert math.isnan(sharpe_ratio(pd.Series([0.01] * 10)))


def test_sharpe_known_value() -> None:
    returns = pd.Series([0.01, -0.01, 0.02, 0.0])
    expected = returns.mean() / returns.std(ddof=1) * math.sqrt(252)
    assert sharpe_ratio(returns) == pytest.approx(expected)


def test_annualised_return_one_year_of_constant_growth() -> None:
    daily = (1.10) ** (1 / 252) - 1  # compounds to +10% over 252 days
    assert annualised_return(pd.Series([daily] * 252)) == pytest.approx(0.10)
