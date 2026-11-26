"""Risk model: covariance matrix of asset returns (Sigma)."""

from __future__ import annotations

from typing import Literal

import pandas as pd


def sample_covariance(returns: pd.DataFrame, lookback_days: int = 252) -> pd.DataFrame:
    """Plain sample covariance of the last ``lookback_days`` daily returns.

    Args:
        returns: WIDE daily returns.
        lookback_days: Window length.

    Returns:
        Square DataFrame (tickers x tickers).

    Steps:
        1. ``returns.tail(lookback_days).dropna(how="any")``.
        2. ``.cov()``.
    """
    raise NotImplementedError


def ledoit_wolf_covariance(returns: pd.DataFrame, lookback_days: int = 252) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage covariance (more stable than the sample estimate).

    Why: with ~250 observations and 10+ assets the sample covariance is noisy and
    optimisers exploit that noise (extreme weights). Shrinkage pulls it toward a
    structured target. A good "why did you choose this" interview answer.

    Steps:
        1. Same window/dropna as ``sample_covariance``.
        2. ``sklearn.covariance.LedoitWolf().fit(window.to_numpy()).covariance_``.
        3. Wrap in a DataFrame with tickers as index and columns.
    """
    raise NotImplementedError


def estimate_covariance(
    returns: pd.DataFrame,
    method: Literal["sample", "ledoit_wolf"],
    lookback_days: int,
    horizon: int = 1,
) -> pd.DataFrame:
    """Dispatch to the chosen estimator and scale to the forecast horizon.

    Args:
        returns: WIDE daily returns.
        method: ``config.optimisation.covariance``.
        lookback_days: ``config.optimisation.covariance_lookback_days``.
        horizon: ``config.target.horizon_days``.

    Returns:
        Covariance of ``horizon``-day returns: ``daily_cov * horizon``.

    Pitfalls:
        - Units must match: mu is a 5-day return, so Sigma must be 5-day
          variance (daily x 5, assuming independent days). Mixing daily Sigma
          with 5-day mu silently changes the effective risk aversion.
    """
    raise NotImplementedError
