"""Tests for optimisation/ (covariance + optimiser)."""

from __future__ import annotations

import pytest

TODO = pytest.mark.skip(reason="TODO: implement, then remove this marker")


@TODO
def test_weights_sum_to_one_and_respect_bounds() -> None:
    """mu for 4 tickers, identity-ish cov, max_weight=0.4. Assert sum == 1
    (``pytest.approx``) and every weight in [0, 0.4].
    """


@TODO
def test_higher_expected_return_gets_higher_weight() -> None:
    """Same variance for all assets, uncorrelated, mu = [0.01, 0.02, 0.03].
    Assert weights are increasing in mu.
    """


@TODO
def test_misaligned_cov_order_is_handled() -> None:
    """Pass cov with tickers in REVERSED order vs mu; result must equal the
    result with correctly ordered cov.
    """


@TODO
def test_infeasible_bounds_raise() -> None:
    """3 tickers with max_weight=0.2 (0.6 < 1): assert ValueError."""


@TODO
def test_ledoit_wolf_is_symmetric_psd(synthetic_prices) -> None:
    """Assert the matrix is symmetric and all eigenvalues >= -1e-12."""


@TODO
def test_equal_weights() -> None:
    """Assert 4 tickers -> 0.25 each."""
