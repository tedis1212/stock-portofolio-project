"""Track record page: strategy vs equal-weight benchmark."""

from __future__ import annotations

import streamlit as st


def render() -> None:
    """Cumulative performance and risk metrics per strategy.

    Steps:
        1. ``rets = load_portfolio_returns()``; pivot to date x strategy.
        2. Cumulative return line chart: ``(1 + rets).cumprod() - 1``.
        3. Metrics table per strategy: annualised return, volatility, Sharpe,
           max drawdown (re-implement the 3-line formulas here: the app must not
           import portfolio_opt, which pulls in heavy ML dependencies).
        4. Drawdown chart (area, negative values).
        5. v2: add the historical ``backtest_strategy`` results (pre-computed by
           the pipeline into a table) alongside the live track record.
    """
    st.info("TODO: implement render() in app/pages/3_Backtest.py (see its docstring).")


st.title("Track Record")
render()
