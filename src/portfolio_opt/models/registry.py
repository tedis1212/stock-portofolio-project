"""Name -> model class lookup, so config.yaml can select models by string."""

from __future__ import annotations

from typing import Any

from portfolio_opt.models.base import ReturnForecaster
from portfolio_opt.models.baselines import HistoricalMeanModel, ZeroReturnModel
from portfolio_opt.models.gbm import LightGBMForecaster

MODEL_REGISTRY: dict[str, type] = {
    ZeroReturnModel.name: ZeroReturnModel,
    HistoricalMeanModel.name: HistoricalMeanModel,
    LightGBMForecaster.name: LightGBMForecaster,
    # v2: ARIMAForecaster.name: ARIMAForecaster, ProphetForecaster.name: ProphetForecaster
}


def get_model(name: str, params: dict[str, Any] | None = None) -> ReturnForecaster:
    """Instantiate a fresh, untrained model by name.

    Args:
        name: Key in ``MODEL_REGISTRY`` (e.g. ``"lightgbm"``).
        params: Constructor kwargs, usually ``config.models.params.get(name, {})``.

    Returns:
        A NEW model instance (important: never reuse a fitted model across CV folds).

    Raises:
        KeyError: Unknown name; message should list the valid names.

    Steps:
        1. Look up the class; raise a helpful KeyError if missing.
        2. ``return cls(**(params or {}))``.
    """
    try:
        cls = MODEL_REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; valid names: {sorted(MODEL_REGISTRY)}") from None
    return cls(**(params or {}))
