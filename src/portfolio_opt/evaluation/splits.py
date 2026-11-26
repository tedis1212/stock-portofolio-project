"""Walk-forward (expanding window) cross-validation splits for panel data.

Why not sklearn's KFold? Shuffled folds train on the future and test on the past,
which leaks information and gives wildly optimistic scores on time series.
"""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd


def walk_forward_splits(
    dates: pd.DatetimeIndex,
    n_splits: int,
    test_size: int,
    gap: int,
) -> Iterator[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Yield ``(train_dates, test_dates)`` pairs, oldest fold first.

    Example with n_splits=3, test_size=2, gap=1 on dates d0..d9::

        fold 1: train d0..d2 | gap d3 | test d4 d5
        fold 2: train d0..d4 | gap d5 | test d6 d7
        fold 3: train d0..d6 | gap d7 | test d8 d9

    Args:
        dates: Unique, sorted dates of the panel
            (``panel.index.get_level_values("date").unique().sort_values()``).
        n_splits: Number of folds.
        test_size: Number of DATES in each test fold.
        gap: Dates dropped between train and test. Set to the target horizon:
            a 5-day forward target at the last train date overlaps the first
            test dates, so without the gap the model "sees" test returns.

    Yields:
        ``(train_dates, test_dates)`` as DatetimeIndexes.

    Raises:
        ValueError: If there are not enough dates for the requested folds.

    Steps:
        1. ``n = len(dates)``; the last test fold ends at ``n``.
        2. For fold i in 0..n_splits-1:
           ``test_start = n - (n_splits - i) * test_size``,
           ``test_end = test_start + test_size``,
           ``train_end = test_start - gap``.
        3. Yield ``dates[:train_end], dates[test_start:test_end]``.

    Pitfalls:
        - Split on DATES, not rows. In a panel, rows from the same date (other
          tickers) must never be split between train and test.
    """
    raise NotImplementedError
