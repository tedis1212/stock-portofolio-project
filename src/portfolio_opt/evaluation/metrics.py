"""Forecast metrics (how good are predictions?) and portfolio metrics (do they make money?).

Interview point: low RMSE does not mean profitable. Direction and RANKING of
returns are what drive the portfolio, so report all of these.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252

# Below this the standard deviation is floating-point noise, not real volatility:
# a series of identical returns can have std ~1e-18 instead of exactly 0.
_ZERO_STD_TOL = 1e-12


# ----------------------------- forecast metrics ---------------------------- #
def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Root mean squared error: ``sqrt(mean((y_true - y_pred) ** 2))``."""
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(err**2)))


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean absolute error: ``mean(|y_true - y_pred|)``."""
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(err)))


def directional_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Share of rows where the predicted SIGN matches the realised sign.

    Steps:
        1. ``(np.sign(y_true) == np.sign(y_pred)).mean()``.

    Pitfalls:
        - ZeroReturnModel predicts sign 0, so it scores ~0 here; that is
          expected, just note it when comparing.
    """
    signs_match = np.sign(np.asarray(y_true, dtype=float)) == np.sign(
        np.asarray(y_pred, dtype=float)
    )
    return float(signs_match.mean())


def information_coefficient(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean daily cross-sectional Spearman rank correlation (the "IC").

    Measures: on each day, did the model RANK the stocks correctly? This is the
    standard quant metric; an IC of 0.02-0.05 is already considered useful.

    Args:
        y_true, y_pred: PANEL-indexed (date, ticker) Series.

    Returns:
        Mean IC over dates. Days where the correlation is undefined (fewer than
        2 tickers, or a constant prediction such as ZeroReturnModel) are
        ignored; ``nan`` if every day is undefined.

    Implementation: Spearman = Pearson correlation of the ranks, computed for
    all dates at once (vectorised; no per-date ``apply`` and no scipy warning
    spam on constant forecasts).
    """
    df = pd.DataFrame({"t": y_true, "p": y_pred}).dropna()
    by_date = df.groupby(level="date")
    ranks = by_date.rank()
    demeaned = ranks - ranks.groupby(level="date").transform("mean")
    sums = (
        pd.DataFrame(
            {
                "cov": demeaned["t"] * demeaned["p"],
                "var_t": demeaned["t"] ** 2,
                "var_p": demeaned["p"] ** 2,
            }
        )
        .groupby(level="date")
        .sum()
    )
    denom = np.sqrt(sums["var_t"] * sums["var_p"])
    daily_ic = (sums["cov"] / denom).where(denom > 0)
    return float(daily_ic.mean())  # mean() skips NaN days


# ----------------------------- portfolio metrics --------------------------- #
def annualised_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Geometric annualised return from daily returns.

    Steps:
        1. ``growth = (1 + returns).prod()``.
        2. ``growth ** (periods_per_year / len(returns)) - 1``.
    """
    if len(returns) == 0:
        return math.nan
    growth = (1 + returns).prod()
    return float(growth ** (periods_per_year / len(returns)) - 1)


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualised Sharpe ratio of daily returns.

    Steps:
        1. ``excess = returns - risk_free_rate / periods_per_year``.
        2. ``excess.mean() / excess.std(ddof=1) * sqrt(periods_per_year)``.
        3. Return ``nan`` if std is 0 (or undefined, e.g. a single return).
    """
    excess = returns - risk_free_rate / periods_per_year
    std = excess.std(ddof=1)
    if not np.isfinite(std) or std < _ZERO_STD_TOL:
        return math.nan
    return float(excess.mean() / std * math.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough fall of the cumulative return curve (a negative number).

    Steps:
        1. ``wealth = (1 + returns).cumprod()``.
        2. ``drawdown = wealth / wealth.cummax() - 1``.
        3. Return ``drawdown.min()``.

    Pitfalls:
        - The starting wealth of 1.0 is a peak too: a strategy that only falls
          from day one has a drawdown, not 0. Hence the ``clip(lower=1.0)``.
    """
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    drawdown = wealth / peak - 1
    return float(drawdown.min())
