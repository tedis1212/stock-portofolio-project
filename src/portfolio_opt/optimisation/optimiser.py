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

import numpy as np
import pandas as pd
from scipy.optimize import minimize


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
    tickers = list(mu.index)
    n = len(tickers)
    if n == 0:
        raise ValueError("mu is empty")
    if mu.index.has_duplicates:
        raise ValueError("mu has duplicate tickers")
    missing = sorted(set(tickers) - set(cov.index) | set(tickers) - set(cov.columns))
    if missing:
        raise ValueError(f"cov is missing tickers present in mu: {missing}")
    if mu.isna().any():
        raise ValueError(f"mu contains NaN for: {sorted(mu.index[mu.isna()])}")
    if min_weight > max_weight:
        raise ValueError(f"min_weight={min_weight} > max_weight={max_weight}")
    if max_weight * n < 1 - 1e-12 or min_weight * n > 1 + 1e-12:
        raise ValueError(
            f"infeasible bounds: {n} assets with weights in [{min_weight}, {max_weight}] "
            "cannot sum to 1"
        )

    mu_arr = mu.to_numpy(dtype=float)
    cov_arr = cov.loc[tickers, tickers].to_numpy(dtype=float)
    if np.isnan(cov_arr).any():
        raise ValueError("cov contains NaN")

    def objective(w: np.ndarray) -> float:
        return float(-(w @ mu_arr - 0.5 * risk_aversion * w @ cov_arr @ w))

    def gradient(w: np.ndarray) -> np.ndarray:
        return -(mu_arr - risk_aversion * cov_arr @ w)

    result = minimize(
        objective,
        x0=np.full(n, 1.0 / n),
        jac=gradient,
        method="SLSQP",
        bounds=[(min_weight, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise ValueError(f"mean-variance optimisation failed: {result.message}")

    w = result.x
    if (w < -1e-9).any():
        raise ValueError(f"optimiser returned negative weights beyond tolerance: {w}")
    w = np.clip(w, 0.0, None)
    w = w / w.sum()
    return pd.Series(w, index=pd.Index(tickers, name="ticker"), name="weight")


def equal_weights(tickers: list[str]) -> pd.Series:
    """Benchmark portfolio: ``1 / n`` in every ticker.

    Interview point: equal weight is notoriously hard to beat after costs.
    Always show your strategy against it.
    """
    if not tickers:
        raise ValueError("tickers is empty")
    n = len(tickers)
    return pd.Series(1.0 / n, index=pd.Index(tickers, name="ticker"), name="weight")


def portfolio_stats(weights: pd.Series, mu: pd.Series, cov: pd.DataFrame) -> dict[str, float]:
    """Expected return, volatility and their ratio for a weight vector.

    Returns:
        ``{"expected_return": w@mu, "volatility": sqrt(w@cov@w), "ratio": ret / vol}``
        (in the horizon's units). Logged by the daily pipeline, shown on the dashboard.
    """
    tickers = list(weights.index)
    w = weights.to_numpy(dtype=float)
    expected_return = float(w @ mu.loc[tickers].to_numpy(dtype=float))
    volatility = float(np.sqrt(w @ cov.loc[tickers, tickers].to_numpy(dtype=float) @ w))
    ratio = expected_return / volatility if volatility > 0 else float("nan")
    return {"expected_return": expected_return, "volatility": volatility, "ratio": ratio}
