"""Dashboard home page.

Run locally:   uv run streamlit run app/streamlit_app.py
Deployed on:   Streamlit Community Cloud (main file path: app/streamlit_app.py)

Pages in app/pages/ appear automatically in the sidebar. Each page only calls
functions from queries.py; no ML code is imported here.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="ML Portfolio Optimiser", layout="wide")


def render_home() -> None:
    """Landing page a recruiter sees first: answer "what is this?" in 10 seconds.

    Steps:
        1. ``weights = load_latest_weights()``; ``updated = load_last_updated()``.
        2. KPI row with ``st.columns(4)`` + ``st.metric``: last updated date,
           number of assets, largest position, active model name.
        3. Two charts side by side (plotly): mean-variance weights as a bar chart
           next to the equal-weight benchmark (pie charts are hard to compare).
        4. A short "How it works" expander: data -> features -> LightGBM ->
           Markowitz -> Postgres -> this app (link to the GitHub repo + architecture).
        5. ``st.caption`` disclaimer: educational project, not financial advice.

    Pitfalls:
        - If the tables are empty (first deploy), show ``st.warning`` instead of
          crashing on an empty DataFrame.
    """
    st.info("TODO: implement render_home() in app/streamlit_app.py (see its docstring).")


st.title("ML-driven Portfolio Optimisation")
st.write(
    "Daily LightGBM return forecasts feed a mean-variance optimiser. "
    "Data is refreshed every weekday by GitHub Actions and stored in Postgres."
)
render_home()
