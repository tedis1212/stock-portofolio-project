"""Portfolio page: how the allocation evolves and what the holdings did."""

from __future__ import annotations

import streamlit as st


def render() -> None:
    """Weights over time + prices of the holdings.

    Steps:
        1. Strategy selector: ``st.radio("Strategy", ["mean_variance", "equal_weight"])``.
        2. ``hist = load_weights_history(strategy)``; plotly stacked area chart
           (x=as_of_date, y=weight, color=ticker).
        3. Ticker multiselect + date input; ``load_prices(tuple(tickers), start)``;
           line chart of prices normalised to 100 at ``start`` (comparable scales).
        4. Latest weights table with ``st.dataframe`` (weights formatted as %).
    """
    st.info("TODO: implement render() in app/pages/1_Portfolio.py (see its docstring).")


st.title("Portfolio")
render()
