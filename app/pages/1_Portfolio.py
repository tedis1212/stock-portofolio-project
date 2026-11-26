"""Portfolio page: how the allocation evolves and what the holdings did."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import plotly.express as px
import streamlit as st
from queries import (
    load_last_updated,
    load_latest_weights,
    load_prices,
    load_tickers,
    load_weights_history,
)

STRATEGIES = {"mean_variance": "Mean-variance", "equal_weight": "Equal-weight"}
HELD_THRESHOLD = 0.001  # weights below 0.1% are optimiser noise, not positions


def _render_weights_history(strategy: str) -> None:
    hist = load_weights_history(strategy)
    if hist.empty:
        st.info("No weights stored for this strategy yet.")
        return
    if hist["as_of_date"].nunique() == 1:
        # An area chart needs at least two dates; until history accumulates, show bars.
        st.caption(
            "Only one rebalance so far: the history chart fills in as the daily pipeline runs."
        )
        fig = px.bar(
            hist.sort_values("weight", ascending=False), x="ticker", y="weight", color="ticker"
        )
        fig.update_layout(showlegend=False, xaxis_title=None)
    else:
        fig = px.area(hist, x="as_of_date", y="weight", color="ticker")
        fig.update_layout(xaxis_title=None, yaxis_range=[0, 1])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Weight", margin={"t": 10})
    st.plotly_chart(fig)


def _render_prices(default_tickers: list[str]) -> None:
    tickers_all = load_tickers()
    last = load_last_updated()
    end = last or pd.Timestamp.today().date()

    col_t, col_d = st.columns([3, 1])
    tickers = col_t.multiselect(
        "Tickers",
        tickers_all,
        default=[t for t in default_tickers if t in tickers_all] or tickers_all[:5],
    )
    start = col_d.date_input("Start", value=end - timedelta(days=365), max_value=end)

    prices = load_prices(tuple(sorted(tickers)), start)
    if prices.empty:
        st.info("Pick at least one ticker with data after the start date.")
        return

    wide = prices.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    normalised = wide / wide.bfill().iloc[0] * 100  # every line starts at 100: comparable
    fig = px.line(normalised, labels={"value": "Price (start = 100)", "date": ""})
    fig.update_layout(legend_title_text="Ticker", margin={"t": 10})
    st.plotly_chart(fig)


def render() -> None:
    """Weights over time + prices of the holdings + the latest allocation table."""
    strategy = st.radio("Strategy", list(STRATEGIES), format_func=STRATEGIES.get, horizontal=True)

    st.subheader("Allocation over time")
    _render_weights_history(strategy)

    latest = load_latest_weights()
    latest = latest[latest["strategy"] == strategy].sort_values("weight", ascending=False)
    held = latest.loc[latest["weight"] > HELD_THRESHOLD, "ticker"].tolist()

    st.subheader("Prices (normalised to 100)")
    _render_prices(held)

    st.subheader("Latest weights")
    if latest.empty:
        st.info("No weights in the latest run for this strategy.")
        return
    table = latest.assign(
        weight=(latest["weight"] * 100).round(2).clip(lower=0),
        as_of_date=latest["as_of_date"].dt.date,
    )[["ticker", "weight", "as_of_date"]]
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "ticker": "Ticker",
            "weight": st.column_config.NumberColumn("Weight", format="%.2f%%"),
            "as_of_date": st.column_config.DateColumn("As of"),
        },
    )


st.title("Portfolio")
render()
