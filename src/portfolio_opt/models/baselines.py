"""Naive baselines. A model is only worth deploying if it beats these.

Interview point: in finance, "predict zero" and "predict the historical mean"
are surprisingly hard to beat. Always report your model AGAINST them.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


class ZeroReturnModel:
    """Predicts a 0% return for everything (the random-walk hypothesis)."""

    name = "zero_return"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ZeroReturnModel:
        """Nothing to learn.

        Steps:
            1. Return ``self``.
        """
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Zeros aligned with ``X``.

        Steps:
            1. ``pd.Series(0.0, index=X.index, name="predicted_return")``.
        """
        return pd.Series(0.0, index=X.index, name="predicted_return")

    def get_params(self) -> dict[str, Any]:
        """No parameters: return ``{}``."""
        return {}


class HistoricalMeanModel:
    """Predicts each ticker's average target over the last ``lookback_days`` dates."""

    name = "historical_mean"

    def __init__(self, lookback_days: int = 252) -> None:
        self.lookback_days = lookback_days
        self.means_: pd.Series | None = None  # fitted: mean target per ticker

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HistoricalMeanModel:
        """Learn the mean target per ticker over the most recent dates.

        Steps:
            1. ``dates = y.index.get_level_values("date").unique().sort_values()``.
            2. Keep rows whose date is in ``dates[-self.lookback_days:]``.
            3. ``self.means_ = y_recent.groupby(level="ticker").mean()``.
            4. Return ``self``.
        """
        dates = y.index.get_level_values("date").unique().sort_values()
        recent = y.index.get_level_values("date").isin(dates[-self.lookback_days :])
        self.means_ = y[recent].groupby(level="ticker").mean()
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Look up each row's ticker mean.

        Steps:
            1. ``tickers = X.index.get_level_values("ticker")``.
            2. ``values = self.means_.reindex(tickers).fillna(0.0).to_numpy()``
               (unseen ticker -> 0).
            3. Return ``pd.Series(values, index=X.index, name="predicted_return")``.

        Raises:
            RuntimeError: If called before ``fit``.
        """
        if self.means_ is None:
            raise RuntimeError("HistoricalMeanModel.predict called before fit")
        tickers = X.index.get_level_values("ticker")
        values = self.means_.reindex(tickers).fillna(0.0).to_numpy()
        return pd.Series(values, index=X.index, name="predicted_return")

    def get_params(self) -> dict[str, Any]:
        """Return ``{"lookback_days": self.lookback_days}``."""
        return {"lookback_days": self.lookback_days}
