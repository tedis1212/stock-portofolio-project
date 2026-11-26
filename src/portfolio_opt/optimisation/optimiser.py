"""Mean-variance (Markowitz) optimisation.

Problem solved::

    maximise    w^T mu  -  (lambda / 2) * w^T Sigma w
    subject to  sum(w) = 1,   min_weight <= w_i <= max_weight

Reference implementation to learn from (same idea, scipy SLSQP):
    ../Prophet-Forecasting-For-Portfolio-Optimisation/src/optimiser.py
Difference here: mu comes DIRECTLY from the model's forecasts (the reference
appends one forecast row to a 252-day historical mean, so forecasts barely matter).
"""

from __future__ import annotations

import pandas as pd


def mean_variance_weights(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_aversion: float,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.Series:
    """Optimal long-only weights.

    Args:
        mu: Expected (forecast) return per ticker, indexed by ticker.
        cov: Covariance matrix (same tickers, same horizon units as ``mu``).
        risk_aversion: lambda; higher = closer to the minimum-variance portfolio.
        min_weight, max_weight: Per-asset bounds.

    Returns:
        Series of weights indexed by ticker, summing to 1.

    Raises:
        ValueError: If inputs are misaligned, the problem is infeasible
            (``max_weight * n < 1`` or ``min_weight * n > 1``) or the solver fails.

    Steps:
        1. Align: ``tickers = list(mu.index)``; ``cov = cov.loc[tickers, tickers]``;
           convert both to numpy.
        2. Objective (minimise the negative): ``-(w @ mu - 0.5 * lam * w @ cov @ w)``.
        3. Constraint ``{"type": "eq", "fun": lambda w: w.sum() - 1}``;
           ``bounds = [(min_weight, max_weight)] * n``; start from equal weights.
        4. ``scipy.optimize.minimize(..., method="SLSQP")``; raise if not ``success``.
        5. Clip tiny negatives (``> -1e-9``) to 0, renormalise to sum 1, return a Series.

    Pitfalls:
        - Mis-ordered tickers between mu and cov is a silent, nasty bug. Step 1 fixes it.
        - Optional upgrade: solve it with ``cvxpy`` (it is a convex QP).
    """
    raise NotImplementedError


def equal_weights(tickers: list[str]) -> pd.Series:
    """Benchmark portfolio: ``1 / n`` in every ticker.

    Interview point: equal weight is notoriously hard to beat after costs.
    Always show your strategy against it.
    """
    raise NotImplementedError


def portfolio_stats(weights: pd.Series, mu: pd.Series, cov: pd.DataFrame) -> dict[str, float]:
    """Expected return, volatility and their ratio for a weight vector.

    Returns:
        ``{"expected_return": w@mu, "volatility": sqrt(w@cov@w), "ratio": ret / vol}``
        (in the horizon's units). Logged by the daily pipeline, shown on the dashboard.
    """
    raise NotImplementedError
