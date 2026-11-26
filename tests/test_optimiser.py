"""Tests for optimisation/ (covariance + optimiser)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from portfolio_opt.features.build_features import compute_returns
from portfolio_opt.optimisation.covariance import (
    estimate_covariance,
    ledoit_wolf_covariance,
    sample_covariance,
)
from portfolio_opt.optimisation.optimiser import (
    equal_weights,
    mean_variance_weights,
    portfolio_stats,
)


def _diag_cov(tickers: list[str], variances: list[float]) -> pd.DataFrame:
    return pd.DataFrame(np.diag(variances), index=tickers, columns=tickers)


def test_weights_sum_to_one_and_respect_bounds() -> None:
    tickers = ["A", "B", "C", "D"]
    mu = pd.Series([0.05, 0.01, 0.02, -0.01], index=tickers)
    cov = _diag_cov(tickers, [0.01, 0.012, 0.011, 0.009]) + 0.002

    w = mean_variance_weights(mu, cov, risk_aversion=1.0, min_weight=0.0, max_weight=0.4)

    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()
    assert (w <= 0.4 + 1e-9).all()
    assert list(w.index) == tickers


def test_higher_expected_return_gets_higher_weight() -> None:
    tickers = ["A", "B", "C"]
    mu = pd.Series([0.01, 0.02, 0.03], index=tickers)
    cov = _diag_cov(tickers, [0.04, 0.04, 0.04])

    w = mean_variance_weights(mu, cov, risk_aversion=5.0)

    assert w["A"] < w["B"] < w["C"]


def test_high_risk_aversion_approaches_min_variance() -> None:
    """With equal mu, the lower-variance asset gets more weight."""
    tickers = ["LOW", "HIGH"]
    mu = pd.Series([0.01, 0.01], index=tickers)
    cov = _diag_cov(tickers, [0.01, 0.04])

    w = mean_variance_weights(mu, cov, risk_aversion=100.0)

    # Minimum variance for uncorrelated assets: w_i proportional to 1 / var_i -> 0.8 / 0.2.
    assert w["LOW"] == pytest.approx(0.8, abs=1e-4)


def test_misaligned_cov_order_is_handled() -> None:
    tickers = ["A", "B", "C"]
    mu = pd.Series([0.01, 0.03, 0.02], index=tickers)
    cov = pd.DataFrame(
        [[0.04, 0.01, 0.00], [0.01, 0.09, 0.02], [0.00, 0.02, 0.02]],
        index=tickers,
        columns=tickers,
    )
    reversed_cov = cov.loc[tickers[::-1], tickers[::-1]]

    expected = mean_variance_weights(mu, cov, risk_aversion=3.0)
    actual = mean_variance_weights(mu, reversed_cov, risk_aversion=3.0)

    pd.testing.assert_series_equal(actual, expected, atol=1e-8)


def test_infeasible_bounds_raise() -> None:
    tickers = ["A", "B", "C"]
    mu = pd.Series([0.01, 0.02, 0.03], index=tickers)
    cov = _diag_cov(tickers, [0.04, 0.04, 0.04])

    with pytest.raises(ValueError, match="infeasible"):
        mean_variance_weights(mu, cov, risk_aversion=5.0, max_weight=0.2)


def test_missing_ticker_in_cov_raises() -> None:
    mu = pd.Series([0.01, 0.02], index=["A", "B"])
    cov = _diag_cov(["A"], [0.04])
    with pytest.raises(ValueError, match="missing"):
        mean_variance_weights(mu, cov, risk_aversion=5.0)


def test_ledoit_wolf_is_symmetric_psd(synthetic_prices) -> None:
    returns = compute_returns(synthetic_prices)
    cov = ledoit_wolf_covariance(returns, lookback_days=252)

    assert list(cov.index) == list(synthetic_prices.columns)
    assert list(cov.columns) == list(synthetic_prices.columns)
    np.testing.assert_allclose(cov.to_numpy(), cov.to_numpy().T)
    assert np.linalg.eigvalsh(cov.to_numpy()).min() >= -1e-12


def test_sample_covariance_uses_lookback_window(synthetic_prices) -> None:
    returns = compute_returns(synthetic_prices)
    cov = sample_covariance(returns, lookback_days=60)
    pd.testing.assert_frame_equal(cov, returns.tail(60).cov())


def test_estimate_covariance_scales_to_horizon(synthetic_prices) -> None:
    returns = compute_returns(synthetic_prices)
    daily = estimate_covariance(returns, "sample", lookback_days=252, horizon=1)
    five_day = estimate_covariance(returns, "sample", lookback_days=252, horizon=5)
    pd.testing.assert_frame_equal(five_day, daily * 5)


def test_equal_weights() -> None:
    w = equal_weights(["A", "B", "C", "D"])
    assert list(w.index) == ["A", "B", "C", "D"]
    assert (w == 0.25).all()


def test_portfolio_stats() -> None:
    tickers = ["A", "B"]
    w = pd.Series([0.5, 0.5], index=tickers)
    mu = pd.Series([0.02, 0.04], index=tickers)
    cov = _diag_cov(tickers, [0.04, 0.04])

    stats = portfolio_stats(w, mu, cov)

    assert stats["expected_return"] == pytest.approx(0.03)
    assert stats["volatility"] == pytest.approx(np.sqrt(0.02))
    assert stats["ratio"] == pytest.approx(0.03 / np.sqrt(0.02))
