"""Data-quality checks run before anything is written to the database.

"Garbage in, garbage out": failing loudly here is better than silently training
on broken prices. Interviewers like to see explicit data validation.
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from portfolio_opt.db.repository import PRICE_COLUMNS

logger = logging.getLogger(__name__)

# A daily move bigger than this is almost always an unadjusted split, not news.
ABSURD_DAILY_RETURN = 0.5


class DataValidationError(ValueError):
    """Raised when downloaded prices fail a quality check."""


def validate_prices(
    df: pd.DataFrame,
    expected_tickers: list[str],
    max_staleness_days: int = 5,
    today: date | None = None,
) -> pd.DataFrame:
    """Check long-format prices and return a cleaned copy.

    Args:
        df: Long DataFrame from ``ingest.fetch_prices``.
        expected_tickers: Every ticker that should be present.
        max_staleness_days: Max allowed calendar days between the newest row and
            today (weekends + a holiday fit in 5).
        today: Reference date for the staleness check (``None`` = the real today).
            Lets tests and historical backfills with an explicit ``end`` pass.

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
    # 1. Schema.
    missing_cols = sorted(set(PRICE_COLUMNS) - set(df.columns))
    if missing_cols:
        raise DataValidationError(f"missing columns: {missing_cols}")
    if df.empty:
        raise DataValidationError("no price rows at all")

    clean = df[PRICE_COLUMNS].copy()
    clean["date"] = pd.to_datetime(clean["date"]).dt.date

    # 2. Coverage: every expected ticker must be present.
    missing_tickers = sorted(set(expected_tickers) - set(clean["ticker"]))
    if missing_tickers:
        raise DataValidationError(f"no rows for tickers: {missing_tickers}")

    # 3. adj_close must be present and strictly positive (counted per ticker).
    bad = clean["adj_close"].isna() | (clean["adj_close"] <= 0)
    if bad.any():
        per_ticker = clean.loc[bad, "ticker"].value_counts().sort_index().to_dict()
        raise DataValidationError(f"NaN or non-positive adj_close rows per ticker: {per_ticker}")

    # 4. Freshness: the newest bar must be recent.
    today = today or date.today()
    newest = max(clean["date"])
    if (today - newest).days > max_staleness_days:
        raise DataValidationError(
            f"stale data: newest date {newest} is more than {max_staleness_days} days "
            f"before {today}"
        )

    # 5. Soft fix: duplicate (date, ticker) rows, keep the last (latest download wins).
    n_before = len(clean)
    clean = clean.drop_duplicates(subset=["date", "ticker"], keep="last")
    if len(clean) < n_before:
        logger.warning("Dropped %d duplicate (date, ticker) rows", n_before - len(clean))

    clean = clean.sort_values(["date", "ticker"]).reset_index(drop=True)

    # 6. Soft check: absurd daily moves (usually a split Yahoo has not adjusted yet).
    returns = clean.groupby("ticker")["adj_close"].pct_change(fill_method=None)
    absurd = clean.loc[returns.abs() > ABSURD_DAILY_RETURN, ["date", "ticker"]]
    for ticker, group in absurd.groupby("ticker"):
        logger.warning(
            "%s: %d daily move(s) above %.0f%% (unadjusted split?), first on %s",
            ticker,
            len(group),
            ABSURD_DAILY_RETURN * 100,
            group["date"].min(),
        )

    return clean
