"""Tests for features/build_features.py."""

from __future__ import annotations

import pandas as pd
import pytest

from portfolio_opt.config import FeatureConfig
from portfolio_opt.features.build_features import (
    TARGET_COL,
    build_feature_matrix,
    compute_returns,
    make_cross_sectional_features,
    make_lag_features,
    make_target,
    split_xy,
)

FEATURE_CFG = FeatureConfig(return_lags=[1, 2, 3, 5, 10, 21], rolling_windows=[5, 21, 63])
HORIZON = 5


def test_compute_returns_first_row_nan_and_values(synthetic_prices: pd.DataFrame) -> None:
    returns = compute_returns(synthetic_prices)

    assert returns.shape == synthetic_prices.shape
    assert returns.iloc[0].isna().all()
    expected = synthetic_prices.iloc[1] / synthetic_prices.iloc[0] - 1
    pd.testing.assert_series_equal(returns.iloc[1], expected, check_names=False)


def test_compute_returns_does_not_invent_zero_returns_over_gaps(
    synthetic_prices: pd.DataFrame,
) -> None:
    prices = synthetic_prices.copy()
    prices.iloc[10, 0] = float("nan")
    returns = compute_returns(prices)
    assert returns.iloc[10:12, 0].isna().all()  # not 0.0 from a forward-fill


def test_lag_1_is_return_up_to_today(synthetic_prices: pd.DataFrame) -> None:
    lags = make_lag_features(compute_returns(synthetic_prices), [1, 2])
    p = synthetic_prices
    t = 50
    date = p.index[t]
    for ticker in p.columns:
        assert lags.loc[(date, ticker), "ret_lag_1"] == pytest.approx(
            p[ticker].iloc[t] / p[ticker].iloc[t - 1] - 1
        )
        assert lags.loc[(date, ticker), "ret_lag_2"] == pytest.approx(
            p[ticker].iloc[t - 1] / p[ticker].iloc[t - 2] - 1
        )


def test_target_is_forward_return(synthetic_prices: pd.DataFrame) -> None:
    target = make_target(synthetic_prices, HORIZON)
    p = synthetic_prices
    t = 100

    assert target.name == TARGET_COL
    for ticker in p.columns:
        assert target.loc[(p.index[t], ticker)] == pytest.approx(
            p[ticker].iloc[t + HORIZON] / p[ticker].iloc[t] - 1
        )
    last_dates = p.index[-HORIZON:]
    assert target.loc[last_dates].isna().all()
    assert target.drop(index=last_dates, level="date").notna().all()


@pytest.mark.parametrize("cutoff", [70, 150, 250])
def test_no_lookahead_leakage(synthetic_prices: pd.DataFrame, cutoff: int) -> None:
    """THE most important test in the project.

    Feature values at date T must be IDENTICAL whether or not data after T exists.
    If a feature changes when future data is added, it uses the future.
    """
    T = synthetic_prices.index[cutoff]
    full = build_feature_matrix(synthetic_prices, FEATURE_CFG, HORIZON)
    truncated = build_feature_matrix(synthetic_prices.loc[:T], FEATURE_CFG, HORIZON)
    feature_cols = [c for c in full.columns if c != TARGET_COL]

    at_t_full = full.xs(T, level="date", drop_level=False)[feature_cols]
    at_t_truncated = truncated.xs(T, level="date", drop_level=False)[feature_cols]

    assert len(at_t_full) == synthetic_prices.shape[1]
    pd.testing.assert_frame_equal(at_t_full, at_t_truncated)


def test_cross_sectional_ranks_use_only_same_date(synthetic_prices: pd.DataFrame) -> None:
    panel = build_feature_matrix(synthetic_prices, FEATURE_CFG, HORIZON)
    ranks = make_cross_sectional_features(panel, ["mom_21", "vol_21"])

    assert list(ranks.columns) == ["mom_21_rank", "vol_21_rank"]
    assert ranks.min().min() > 0
    assert ranks.max().max() == pytest.approx(1.0)
    # Ranks on date T computed from that date's rows alone match the full computation.
    T = panel.index.get_level_values("date")[-1]
    alone = make_cross_sectional_features(panel.xs(T, level="date", drop_level=False), ["mom_21"])
    pd.testing.assert_series_equal(
        alone["mom_21_rank"], ranks.xs(T, level="date", drop_level=False)["mom_21_rank"]
    )


def test_feature_matrix_shape_and_warmup(synthetic_prices: pd.DataFrame) -> None:
    panel = build_feature_matrix(synthetic_prices, FEATURE_CFG, HORIZON)
    feature_cols = [c for c in panel.columns if c != TARGET_COL]

    assert panel.index.names == ["date", "ticker"]
    assert panel.index.is_monotonic_increasing
    assert {"ret_lag_21", "vol_63", "mom_63", "zscore_63", TARGET_COL} <= set(panel.columns)
    assert len(feature_cols) == len(FEATURE_CFG.return_lags) + 3 * len(FEATURE_CFG.rolling_windows)
    assert panel[feature_cols].notna().all().all()
    # Longest look-back is 63 days of returns -> first usable date is index 63.
    assert panel.index.get_level_values("date").min() == synthetic_prices.index[63]
    # Live rows (unknown target) are kept: exactly the last HORIZON dates.
    unknown_dates = panel.index[panel[TARGET_COL].isna()].get_level_values("date").unique()
    assert list(unknown_dates) == list(synthetic_prices.index[-HORIZON:])


def test_split_xy_live_rows_are_last_date(synthetic_prices: pd.DataFrame) -> None:
    panel = build_feature_matrix(synthetic_prices, FEATURE_CFG, HORIZON)
    X_train, y_train, X_live = split_xy(panel)

    last_date = synthetic_prices.index[-1]
    assert len(X_live) == synthetic_prices.shape[1]
    assert (X_live.index.get_level_values("date") == last_date).all()
    assert sorted(X_live.index.get_level_values("ticker")) == sorted(synthetic_prices.columns)
    assert y_train.notna().all()
    assert X_train.index.equals(y_train.index)
    assert X_live.index.intersection(X_train.index).empty
    assert TARGET_COL not in X_train.columns
    assert TARGET_COL not in X_live.columns
