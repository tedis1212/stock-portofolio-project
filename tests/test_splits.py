"""Tests for evaluation/splits.py."""

from __future__ import annotations

import pandas as pd
import pytest

from portfolio_opt.evaluation.splits import walk_forward_splits

DATES = pd.bdate_range("2024-01-01", periods=100)
N_SPLITS, TEST_SIZE, GAP = 4, 10, 5


def test_train_always_before_test_with_gap() -> None:
    for train, test in walk_forward_splits(DATES, N_SPLITS, TEST_SIZE, GAP):
        assert train.max() < test.min()
        n_between = DATES.get_loc(test.min()) - DATES.get_loc(train.max()) - 1
        assert n_between >= GAP


def test_number_and_size_of_folds() -> None:
    folds = list(walk_forward_splits(DATES, N_SPLITS, TEST_SIZE, GAP))

    assert len(folds) == N_SPLITS
    assert all(len(test) == TEST_SIZE for _, test in folds)
    assert folds[-1][1][-1] == DATES[-1]
    all_test_dates = [d for _, test in folds for d in test]
    assert len(all_test_dates) == len(set(all_test_dates))
    # Expanding window: every fold trains on more history, always from the first date.
    train_sizes = [len(train) for train, _ in folds]
    assert train_sizes == sorted(train_sizes)
    assert all(train[0] == DATES[0] for train, _ in folds)


def test_docstring_example() -> None:
    dates = pd.bdate_range("2024-01-01", periods=10)
    folds = list(walk_forward_splits(dates, n_splits=3, test_size=2, gap=1))
    assert [(len(tr), list(te)) for tr, te in folds] == [
        (3, list(dates[4:6])),
        (5, list(dates[6:8])),
        (7, list(dates[8:10])),
    ]


def test_raises_when_not_enough_dates() -> None:
    # 4 * 10 + 5 = 45 -> needs at least 46 dates (one for training).
    with pytest.raises(ValueError, match="not enough dates"):
        walk_forward_splits(DATES[:45], N_SPLITS, TEST_SIZE, GAP)
    # Exactly one training date in the first fold is allowed.
    first_train, _ = next(iter(walk_forward_splits(DATES[:46], N_SPLITS, TEST_SIZE, GAP)))
    assert len(first_train) == 1


@pytest.mark.parametrize(("n_splits", "test_size", "gap"), [(0, 10, 5), (4, 0, 5), (4, 10, -1)])
def test_raises_on_invalid_arguments(n_splits: int, test_size: int, gap: int) -> None:
    with pytest.raises(ValueError):
        walk_forward_splits(DATES, n_splits, test_size, gap)
