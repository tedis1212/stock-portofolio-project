"""Model performance page: are the forecasts any good, and better than baselines?"""

from __future__ import annotations

import streamlit as st


def render() -> None:
    """Live (out-of-sample) accuracy of every model.

    Steps:
        1. ``acc = load_prediction_accuracy()``; if empty, ``st.info`` that
           predictions need ``horizon`` days to mature, then return.
        2. Summary table grouped by ``model_name``: count, directional accuracy
           (mean of ``direction_correct``), MAE, Spearman IC per day averaged.
           Highlight whether LightGBM beats the baselines.
        3. Scatter plot predicted vs realised return (color=model_name) with a
           y = x reference line.
        4. Rolling 20-day directional accuracy per model over time (line chart).

    Interview point: this is TRUE out-of-sample evidence (predictions were
    stored before the outcome was known), stronger than any backtest.
    """
    st.info("TODO: implement render() in app/pages/2_Model_Performance.py (see its docstring).")


st.title("Model Performance")
render()
