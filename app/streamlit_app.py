"""Dashboard home page.

Run locally:   uv run streamlit run app/streamlit_app.py
Deployed on:   Streamlit Community Cloud (main file path: app/streamlit_app.py)

Pages in app/pages/ appear automatically in the sidebar. Each page only calls
functions from queries.py; no ML code is imported here.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from queries import load_active_model, load_last_updated, load_latest_weights

REPO_URL = "https://github.com/tedis1212/stock-portofolio-project"
HELD_THRESHOLD = 0.001  # weights below 0.1% are optimiser noise, not positions

st.set_page_config(page_title="ML Portfolio Optimiser", layout="wide")


def _weights_bar(weights: pd.DataFrame, title: str, y_max: float):
    """Bar chart of one strategy's weights, sorted, on a shared y-axis scale."""
    fig = px.bar(
        weights.sort_values("weight", ascending=False),
        x="ticker",
        y="weight",
        title=title,
        text_auto=".1%",
    )
    fig.update_layout(
        yaxis_tickformat=".0%",
        yaxis_range=[0, y_max],
        xaxis_title=None,
        yaxis_title="Weight",
        margin={"t": 50, "b": 10},
    )
    return fig


def render_home() -> None:
    """Landing page: answer "what is this?" in 10 seconds."""
    weights = load_latest_weights()
    updated = load_last_updated()

    if weights.empty or updated is None:
        st.warning(
            "No portfolio yet: the daily pipeline has not written any weights. "
            "Check back after the next weekday run."
        )
        return

    mv = weights[weights["strategy"] == "mean_variance"]
    ew = weights[weights["strategy"] == "equal_weight"]
    held = mv[mv["weight"] > HELD_THRESHOLD]
    top = mv.loc[mv["weight"].idxmax()] if not mv.empty else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last updated", updated.strftime("%d %b %Y"))
    c2.metric("Assets held", f"{len(held)} / {weights['ticker'].nunique()}")
    c3.metric(
        "Largest position",
        top["ticker"] if top is not None else "-",
        f"{top['weight']:.1%}" if top is not None else None,
        delta_color="off",
    )
    c4.metric("Active model", load_active_model() or "-")

    y_max = max(weights["weight"].max() * 1.15, 0.05)
    left, right = st.columns(2)
    if mv.empty:
        left.info("No mean-variance weights in the latest run.")
    else:
        left.plotly_chart(_weights_bar(mv, "Mean-variance (model-driven)", y_max))
    if ew.empty:
        right.info("No equal-weight benchmark in the latest run.")
    else:
        right.plotly_chart(_weights_bar(ew, "Equal-weight benchmark", y_max))

    with st.expander("How it works"):
        st.markdown(
            f"""
1. **Data**: daily adjusted prices from Yahoo Finance, validated and upserted into Postgres (Neon).
2. **Features**: lagged returns, rolling volatility and momentum; strictly past data only
   (a unit test guards against look-ahead leakage).
3. **Forecast**: LightGBM predicts each stock's forward 5-day return, benchmarked against
   naive baselines with walk-forward cross-validation.
4. **Optimise**: Markowitz mean-variance with a Ledoit-Wolf covariance, long-only,
   max 30% per stock.
5. **Store**: predictions, weights and model versions (git SHA, params, CV metrics) go to Postgres.
6. **Serve**: this app reads the database with a read-only role. GitHub Actions runs the
   pipeline every weekday.

Source code: [{REPO_URL}]({REPO_URL})
"""
        )

    st.caption(
        "Educational project, not financial advice. Past performance does not "
        "guarantee future results."
    )


st.title("ML-driven Portfolio Optimisation")
st.write(
    "Daily LightGBM return forecasts feed a mean-variance optimiser. "
    "Data is refreshed every weekday by GitHub Actions and stored in Postgres."
)
render_home()
