"""Tests for config.py: YAML loading/validation and secrets from the environment."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from portfolio_opt.config import DEFAULT_CONFIG_PATH, load_config, load_secrets


def _write_config(tmp_path: Path, **overrides: dict) -> Path:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    for section, values in overrides.items():
        raw[section].update(values)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_load_config_default_file() -> None:
    config = load_config()
    assert config.models.active in config.models.candidates
    assert len(config.universe.tickers) >= 2


def test_load_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_load_config_rejects_unknown_active_model(tmp_path: Path) -> None:
    path = _write_config(tmp_path, models={"active": "not_a_model"})
    with pytest.raises(ValueError, match="models.active"):
        load_config(path)


def test_load_config_rejects_infeasible_max_weight(tmp_path: Path) -> None:
    # 10 tickers x 5% = 50%: weights can never sum to 1.
    path = _write_config(tmp_path, optimisation={"max_weight": 0.05})
    with pytest.raises(ValueError, match="no feasible solution"):
        load_config(path)


def test_load_secrets_reads_env_and_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:hunter2@host/db")
    secrets = load_secrets()
    assert secrets.database_url is not None
    assert secrets.database_url.get_secret_value().endswith("@host/db")
    assert "hunter2" not in repr(secrets)
