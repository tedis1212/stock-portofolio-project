"""Tests for evaluation/splits.py."""

from __future__ import annotations

import pytest

TODO = pytest.mark.skip(reason="TODO: implement, then remove this marker")


@TODO
def test_train_always_before_test_with_gap() -> None:
    """For dates = ``pd.bdate_range("2024-01-01", periods=100)``, n_splits=4,
    test_size=10, gap=5. Assert for every fold: ``train.max() < test.min()``
    and at least ``gap`` dates lie strictly between them.
    """


@TODO
def test_number_and_size_of_folds() -> None:
    """Assert exactly ``n_splits`` folds, each test fold has ``test_size`` dates,
    the last test fold ends at the last date, and test folds don't overlap.
    """


@TODO
def test_raises_when_not_enough_dates() -> None:
    """Assert ``ValueError`` when ``n_splits * test_size + gap >= len(dates)``."""
