"""Data-quality checks run before anything is written to the database.

"Garbage in, garbage out": failing loudly here is better than silently training
on broken prices. Interviewers like to see explicit data validation.
"""

from __future__ import annotations

import pandas as pd


class DataValidationError(ValueError):
    """Raised when downloaded prices fail a quality check."""


def validate_prices(
    df: pd.DataFrame,
    expected_tickers: list[str],
    max_staleness_days: int = 5,
) -> pd.DataFrame:
    """Check long-format prices and return a cleaned copy.

    Args:
        df: Long DataFrame from ``ingest.fetch_prices``.
        expected_tickers: Every ticker that should be present.
        max_staleness_days: Max allowed calendar days between the newest row and
            today (weekends + a holiday fit in 5).

    Returns:
        A cleaned copy of ``df`` (duplicates dropped, sorted).

    Raises:
        DataValidationError: On any hard failure (message says which check).

    Steps (hard failures -> raise):
        1. Required columns present (``repository.PRICE_COLUMNS``).
        2. Every ticker in ``expected_tickers`` appears at least once.
        3. ``adj_close`` has no NaN and is strictly positive.
        4. Newest date is within ``max_staleness_days`` of today.
    Steps (soft fixes -> log a warning and fix):
        5. Drop duplicate ``(date, ticker)`` rows, keeping the last.
        6. Warn (do not raise) on absurd daily moves, e.g. ``|return| > 50%``,
           usually a split Yahoo has not adjusted yet.

    Pitfalls:
        - Run checks per ticker with ``groupby("ticker")``: one broken ticker
          should be named in the error message.
    """
    raise NotImplementedError
