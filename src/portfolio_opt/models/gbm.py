"""Gradient-boosted trees (LightGBM) on the pooled feature panel."""

from __future__ import annotations

from typing import Any

import pandas as pd


class LightGBMForecaster:
    """Wraps ``lightgbm.LGBMRegressor`` behind the ``ReturnForecaster`` interface."""

    name = "lightgbm"

    def __init__(self, **params: Any) -> None:
        """Store hyper-parameters (from ``config.models.params.lightgbm``)."""
        self.params = params
        self.model_: Any = None  # fitted LGBMRegressor
        self.feature_names_: list[str] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LightGBMForecaster:
        """Train the regressor.

        Steps:
            1. ``from lightgbm import LGBMRegressor`` (import here, so modules that
               don't train, like the dashboard, never need lightgbm).
            2. ``self.feature_names_ = list(X.columns)``.
            3. ``self.model_ = LGBMRegressor(**self.params).fit(X, y)``.
            4. Return ``self``.

        Pitfalls:
            - Daily returns are very noisy: keep trees shallow (``num_leaves``
              small, ``min_child_samples`` large) or the model memorises noise.
            - Optional: winsorise ``y`` at the 1st/99th percentile to reduce the
              influence of crash days. Mention it in the README if you do.
        """
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Predict forward returns.

        Steps:
            1. Raise ``RuntimeError`` if not fitted.
            2. ``X = X[self.feature_names_]`` (same column order as training).
            3. Return ``pd.Series(self.model_.predict(X), index=X.index,
               name="predicted_return")``.
        """
        raise NotImplementedError

    def get_params(self) -> dict[str, Any]:
        """Return ``dict(self.params)``."""
        raise NotImplementedError

    def feature_importances(self) -> pd.Series:
        """Gain-based feature importances, sorted descending (for notebook 02 / README).

        Steps:
            1. ``self.model_.booster_.feature_importance(importance_type="gain")``.
            2. Wrap in a Series indexed by ``self.feature_names_``; sort descending.
        """
        raise NotImplementedError
