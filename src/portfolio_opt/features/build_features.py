"""Build the modelling dataset.

Data shapes used throughout the project:

* WIDE  : index = date, columns = tickers          (prices, returns)
* PANEL : index = MultiIndex(date, ticker), columns = features (+ target)

One model is trained on the PANEL of all tickers together ("pooled" model):
more training rows than one model per ticker, and it learns patterns shared
across stocks. ``ticker`` is NOT a feature (it would just memorise each stock).

THE GOLDEN RULE (no look-ahead / leakage): a feature at date t may only use
information available at the close of day t. Only the TARGET looks forward.
tests/test_features.py has a test that enforces this.
"""

from __future__ import annotations

import pandas as pd

from portfolio_opt.config import FeatureConfig

TARGET_COL = "target_fwd_return"


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns from WIDE prices.

    Args:
        prices: WIDE adjusted close prices.

    Returns:
        WIDE DataFrame ``r_t = p_t / p_{t-1} - 1``, same shape, first row NaN.

    Steps:
        1. ``prices.pct_change(fill_method=None)``.

    Pitfalls:
        - ``fill_method=None``: pandas' old default forward-filled gaps, inventing
          zero returns on missing days.
    """
    raise NotImplementedError


def make_lag_features(returns: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    """Lagged daily returns as features.

    Args:
        returns: WIDE daily returns.
        lags: e.g. ``[1, 2, 3, 5, 10, 21]``.

    Returns:
        PANEL with columns ``ret_lag_{k}``.

    Steps:
        1. For each k: ``returns.shift(k - 1)`` so that ``ret_lag_1`` at date t is
           the return from t-1 to t (known at the close of t).
        2. ``.stack()`` each WIDE frame to a Series indexed (date, ticker) and
           ``pd.concat(..., axis=1)`` them into a PANEL.

    Pitfalls:
        - Think carefully about the shift: ``returns.shift(-1)`` would be the
          FUTURE return (leakage). Positive shifts look backwards.
    """
    raise NotImplementedError


def make_rolling_features(
    prices: pd.DataFrame, returns: pd.DataFrame, windows: list[int]
) -> pd.DataFrame:
    """Rolling-window features (volatility, momentum, mean reversion).

    Args:
        prices: WIDE prices.
        returns: WIDE daily returns.
        windows: e.g. ``[5, 21, 63]``.

    Returns:
        PANEL with, for each window w:
        ``vol_{w}``  = rolling std of daily returns,
        ``mom_{w}``  = ``prices / prices.shift(w) - 1``  (w-day momentum),
        ``zscore_{w}`` = ``(price - rolling_mean) / rolling_std`` of price.

    Steps:
        1. Use ``.rolling(w, min_periods=w)`` so early rows are NaN rather than
           noisy estimates from 2 points.
        2. Stack each WIDE result to PANEL and concat.

    Pitfalls:
        - Never ``.rolling(..., center=True)``: that uses future data.
    """
    raise NotImplementedError


def make_cross_sectional_features(panel: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Rank features across tickers on each date (e.g. "momentum rank today").

    Args:
        panel: PANEL of features.
        columns: Which columns to rank, e.g. ``["mom_21", "vol_21"]``.

    Returns:
        PANEL with columns ``{col}_rank`` in ``[0, 1]``.

    Steps:
        1. ``panel[columns].groupby(level="date").rank(pct=True)``.
        2. Add the ``_rank`` suffix.

    Why: relative strength vs other stocks is often more predictive (and more
    stable across market regimes) than raw values. Optional for the MVP.
    """
    raise NotImplementedError


def make_target(prices: pd.DataFrame, horizon: int) -> pd.Series:
    """Forward ``horizon``-day return: the quantity the model predicts.

    Args:
        prices: WIDE prices.
        horizon: Trading days ahead, e.g. 5.

    Returns:
        PANEL-indexed Series named ``TARGET_COL``:
        ``target_t = p_{t+horizon} / p_t - 1``. NaN for the last ``horizon``
        dates (future not known yet). Those are exactly the rows we predict live.

    Steps:
        1. ``prices.shift(-horizon) / prices - 1`` (negative shift = future: allowed
           ONLY for the target).
        2. ``.stack(future_stack=True)`` (keeps NaN rows) and rename.
    """
    raise NotImplementedError


def build_feature_matrix(
    prices: pd.DataFrame, feature_cfg: FeatureConfig, horizon: int
) -> pd.DataFrame:
    """Full PANEL: all features + target, ready for modelling.

    Args:
        prices: WIDE adjusted close prices from ``repository.load_prices``.
        feature_cfg: ``config.features``.
        horizon: ``config.target.horizon_days``.

    Returns:
        PANEL indexed (date, ticker) with feature columns + ``TARGET_COL``.
        Rows where any FEATURE is NaN (warm-up period) are dropped; rows where
        only the TARGET is NaN are kept (they are the live prediction rows).

    Steps:
        1. ``returns = compute_returns(prices)``.
        2. Concat lag, rolling (and optionally cross-sectional) features.
        3. Join ``make_target(prices, horizon)``.
        4. Drop rows with NaN in feature columns; sort the index.
    """
    raise NotImplementedError


def split_xy(
    panel: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Split the PANEL into training data and the live (latest date) rows.

    Args:
        panel: Output of ``build_feature_matrix``.

    Returns:
        ``(X_train, y_train, X_live)``:
        * ``X_train``, ``y_train``: rows whose target is known (not NaN).
        * ``X_live``: feature rows for the LAST date in the panel (target unknown).
          Predicting on these gives today's forecasts.

    Steps:
        1. ``feature_cols = [c for c in panel.columns if c != TARGET_COL]``.
        2. ``known = panel[TARGET_COL].notna()``.
        3. ``last_date = panel.index.get_level_values("date").max()``.
        4. ``X_live = panel.xs(last_date, level="date", drop_level=False)[feature_cols]``.
    """
    raise NotImplementedError
