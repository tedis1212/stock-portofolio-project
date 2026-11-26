"""Configuration loading.

Two sources of configuration, deliberately kept separate:

1. ``configs/config.yaml`` -> NON-secret settings (tickers, model params, ...).
   Committed to git, so every change is versioned and reviewable.
2. Environment variables / ``.env`` -> SECRETS (database URLs).
   Never committed. In GitHub Actions they come from repository secrets.

The pydantic classes below are complete: they define and validate the shape of
config.yaml. You only need to implement ``load_config`` and ``load_secrets``.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
SQL_DIR = PROJECT_ROOT / "sql"


# --------------------------------------------------------------------------- #
# Non-secret config (mirrors configs/config.yaml section by section)
# --------------------------------------------------------------------------- #
class UniverseConfig(BaseModel):
    tickers: list[str] = Field(min_length=2)
    benchmark: str = "SPY"


class DataConfig(BaseModel):
    start_date: date
    price_column: str = "adj_close"


class FeatureConfig(BaseModel):
    return_lags: list[int]
    rolling_windows: list[int]


class TargetConfig(BaseModel):
    horizon_days: int = Field(default=5, ge=1)


class ModelsConfig(BaseModel):
    active: str
    candidates: list[str]
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)


class EvaluationConfig(BaseModel):
    n_splits: int = Field(default=5, ge=2)
    test_size_days: int = Field(default=63, ge=1)


class OptimisationConfig(BaseModel):
    risk_aversion: float = Field(default=5.0, gt=0)
    min_weight: float = Field(default=0.0, ge=0)
    max_weight: float = Field(default=0.30, le=1)
    covariance: Literal["sample", "ledoit_wolf"] = "ledoit_wolf"
    covariance_lookback_days: int = 252


class ProjectConfig(BaseModel):
    universe: UniverseConfig
    data: DataConfig
    features: FeatureConfig
    target: TargetConfig
    models: ModelsConfig
    evaluation: EvaluationConfig
    optimisation: OptimisationConfig


# --------------------------------------------------------------------------- #
# Secrets (read from environment variables, falling back to the .env file)
# --------------------------------------------------------------------------- #
class Secrets(BaseSettings):
    """Env var DATABASE_URL -> field database_url (pydantic-settings is case-insensitive)."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    database_url: SecretStr | None = None
    database_url_readonly: SecretStr | None = None


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> ProjectConfig:
    """Read configs/config.yaml and validate it into a ``ProjectConfig``.

    Args:
        path: Path to the YAML file. Defaults to ``configs/config.yaml``.

    Returns:
        A validated ``ProjectConfig`` (typos / wrong types fail loudly here,
        not halfway through the daily pipeline).

    Raises:
        FileNotFoundError: If the file does not exist.
        pydantic.ValidationError: If the YAML does not match the schema.

    Steps:
        1. Open ``path`` and parse it with ``yaml.safe_load`` (never ``yaml.load``:
           it can execute arbitrary code).
        2. Return ``ProjectConfig.model_validate(raw_dict)``.

    Pitfalls:
        - Also validate that ``models.active`` is in ``models.candidates`` and
          that ``max_weight * len(tickers) >= 1`` (otherwise the optimiser has
          no feasible solution). Raise ``ValueError`` with a clear message.
    """
    with Path(path).open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    config = ProjectConfig.model_validate(raw)

    if config.models.active not in config.models.candidates:
        raise ValueError(
            f"models.active={config.models.active!r} must be one of "
            f"models.candidates={config.models.candidates}"
        )
    n_tickers = len(config.universe.tickers)
    if config.optimisation.max_weight * n_tickers < 1:
        raise ValueError(
            f"optimisation.max_weight={config.optimisation.max_weight} x {n_tickers} tickers "
            "< 1: weights cannot sum to 1, the optimiser has no feasible solution"
        )
    if config.optimisation.min_weight > config.optimisation.max_weight:
        raise ValueError("optimisation.min_weight must be <= optimisation.max_weight")
    return config


def load_secrets() -> Secrets:
    """Load secrets from environment variables (or the local .env file).

    Returns:
        A ``Secrets`` instance. Fields are ``SecretStr`` so they are masked as
        ``'**********'`` if accidentally printed or logged; call
        ``.get_secret_value()`` only at the moment you create the DB engine.

    Steps:
        1. Return ``Secrets()``: pydantic-settings reads the env vars itself.

    Pitfalls:
        - Locally the values come from ``.env``; in GitHub Actions from
          ``secrets.DATABASE_URL`` mapped to an env var in daily.yml.
    """
    return Secrets()
