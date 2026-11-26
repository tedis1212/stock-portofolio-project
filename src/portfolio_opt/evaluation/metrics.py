"""Forecast metrics (how good are predictions?) and portfolio metrics (do they make money?).

Interview point: low RMSE does not mean profitable. Direction and RANKING of
returns are what drive the portfolio, so report all of these.
"""

from __future__ import annotations

import pandas as pd

TRADING_DAYS_PER_YEAR = 252


# ----------------------------- forecast metrics ---------------------------- #
def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Root mean squared error: ``sqrt(mean((y_true - y_pred) ** 2))``."""
    raise NotImplementedError


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean absolute error: ``mean(|y_true - y_pred|)``."""
    raise NotImplementedError


def directional_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Share of rows where the predicted SIGN matches the realised sign.

    Steps:
        1. ``(np.sign(y_true) == np.sign(y_pred)).mean()``.

    Pitfalls:
        - ZeroReturnModel predicts sign 0, so it scores ~0 here; that is
          expected, just note it when comparing.
    """
    raise NotImplementedError


def information_coefficient(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean daily cross-sectional Spearman rank correlation (the "IC").

    Measures: on each day, did the model RANK the stocks correctly? This is the
    standard quant metric; an IC of 0.02-0.05 is already considered useful.

    Args:
        y_true, y_pred: PANEL-indexed (date, ticker) Series.

    Steps:
        1. ``df = pd.DataFrame({"t": y_true, "p": y_pred})``.
        2. ``df.groupby(level="date").apply(lambda g: g["t"].corr(g["p"], method="spearman"))``.
        3. Return the mean over dates (ignore NaN days).
    """
    raise NotImplementedError


# ----------------------------- portfolio metrics --------------------------- #
def annualised_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Geometric annualised return from daily returns.

    Steps:
        1. ``growth = (1 + returns).prod()``.
        2. ``growth ** (periods_per_year / len(returns)) - 1``.
    """
    raise NotImplementedError


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualised Sharpe ratio of daily returns.

    Steps:
        1. ``excess = returns - risk_free_rate / periods_per_year``.
        2. ``excess.mean() / excess.std(ddof=1) * sqrt(periods_per_year)``.
        3. Return ``nan`` if std is 0.
    """
    raise NotImplementedError


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough fall of the cumulative return curve (a negative number).

    Steps:
        1. ``wealth = (1 + returns).cumprod()``.
        2. ``drawdown = wealth / wealth.cummax() - 1``.
        3. Return ``drawdown.min()``.
    """
    raise NotImplementedError
