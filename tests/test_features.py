"""Tests for features/build_features.py.

Workflow: implement the function, delete its ``@TODO`` line, make the test pass.
"""

from __future__ import annotations

import pandas as pd
import pytest

TODO = pytest.mark.skip(reason="TODO: implement, then remove this marker")


@TODO
def test_compute_returns_first_row_nan_and_values(synthetic_prices: pd.DataFrame) -> None:
    """Assert: first row is all NaN; row 1 equals ``p1 / p0 - 1`` for every ticker."""


@TODO
def test_lag_1_is_return_up_to_today(synthetic_prices: pd.DataFrame) -> None:
    """Assert: ``ret_lag_1`` at (date t, ticker) == ``p_t / p_{t-1} - 1``.

    And ``ret_lag_2`` at t == the return from t-2 to t-1.
    """


@TODO
def test_target_is_forward_return(synthetic_prices: pd.DataFrame) -> None:
    """Assert: target at t == ``p_{t+5} / p_t - 1`` and the last 5 dates are NaN."""


@TODO
def test_no_lookahead_leakage(synthetic_prices: pd.DataFrame) -> None:
    """THE most important test in the project.

    Build features on the full price history and on history truncated at date T
    (``synthetic_prices.loc[:T]``). Feature values at date T must be IDENTICAL
    in both. If a feature changes when future data is added, it uses the future.
    Use ``pd.testing.assert_frame_equal`` on the rows for date T (feature
    columns only, not the target).
    """


@TODO
def test_split_xy_live_rows_are_last_date(synthetic_prices: pd.DataFrame) -> None:
    """Assert: ``X_live`` contains exactly one row per ticker, all at the last
    date; ``y_train`` has no NaN; no row of ``X_live`` is in ``X_train``.
    """
