"""The common interface every forecaster implements (complete, nothing to fill in).

Because baselines, LightGBM and (v2) ARIMA/Prophet all share this interface,
the evaluation code and the daily pipeline never care WHICH model they run:
swap models by changing ``models.active`` in config.yaml.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class ReturnForecaster(Protocol):
    """Predicts forward returns for a PANEL of (date, ticker) rows.

    Attributes:
        name: Stable identifier stored in the DB (``predictions.model_name``).
    """

    name: str

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ReturnForecaster:
        """Train on PANEL features ``X`` and target ``y``; return ``self``."""
        ...

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Return predicted forward returns as a Series with the SAME index as ``X``."""
        ...

    def get_params(self) -> dict[str, Any]:
        """Hyper-parameters, JSON-serialisable (logged to ``model_runs.params_json``)."""
        ...
