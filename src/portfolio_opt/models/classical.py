"""v2 (after the MVP): classical per-ticker time-series forecasters.

Not registered in ``registry.MODEL_REGISTRY`` yet. When you implement these:
    uv add --group v2 statsmodels prophet
then register them and add their names to ``models.candidates`` in config.yaml.
The walk-forward evaluation will compare them to the baselines and LightGBM
automatically: that comparison table is a great README section.

Unlike LightGBM (one pooled model on engineered features), these fit ONE model
PER TICKER on that ticker's own price history and ignore the feature columns.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


class ARIMAForecaster:
    """ARIMA on each ticker's daily returns; forecast summed over the horizon."""

    name = "arima"

    def __init__(self, order: tuple[int, int, int] = (1, 0, 1), horizon: int = 5) -> None:
        self.order = order
        self.horizon = horizon
        self.fitted_: dict[str, Any] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ARIMAForecaster:
        """Fit one ``statsmodels.tsa.arima.model.ARIMA`` per ticker.

        Steps:
            1. You need DAILY returns per ticker, not the h-day target ``y``:
               pass them in via the ``ret_lag_1`` column of ``X`` (it IS the
               daily return at each date).
            2. For each ticker: ``ARIMA(series, order=self.order).fit()``; store.

        Pitfalls:
            - Model returns, not prices (prices are non-stationary).
            - Fitting per ticker per CV fold is slow; keep the universe small.
        """
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Forecast ``horizon`` daily returns per ticker and compound them.

        Steps:
            1. ``fc = fitted.forecast(steps=self.horizon)``.
            2. ``(1 + fc).prod() - 1`` = forward h-day return; broadcast to X's rows.
        """
        raise NotImplementedError

    def get_params(self) -> dict[str, Any]:
        """Return ``{"order": list(self.order), "horizon": self.horizon}``."""
        raise NotImplementedError


class ProphetForecaster:
    """Prophet on each ticker's price series (the reference project's approach)."""

    name = "prophet"

    def __init__(self, horizon: int = 5, **prophet_params: Any) -> None:
        self.horizon = horizon
        self.prophet_params = prophet_params
        self.fitted_: dict[str, Any] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ProphetForecaster:
        """Fit one Prophet model per ticker on its price history.

        Pitfalls:
            - Use BUSINESS days for future dates: ``make_future_dataframe(
              periods=h, freq="B")``. The reference project uses ``freq="D"``,
              so a Friday forecast lands on Saturday.
        """
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predicted price at t+h divided by price at t, minus 1, per ticker."""
        raise NotImplementedError

    def get_params(self) -> dict[str, Any]:
        """Return horizon + prophet params."""
        raise NotImplementedError
