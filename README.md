# ML-driven Portfolio Optimisation

<!-- After the first push, add the CI badge:
![CI](https://github.com/<you>/<repo>/actions/workflows/ci.yml/badge.svg) -->

**Live dashboard:** _<add your streamlit.app link here>_ · updated every US trading day by GitHub Actions

An end-to-end ML system that, every trading day:

1. ingests stock prices into a **Postgres** database (SQL upserts, views, window functions),
2. engineers leakage-safe features and forecasts 5-day forward returns with **LightGBM**,
   benchmarked against naive baselines using **walk-forward cross-validation**,
3. turns the forecasts into portfolio weights with **Markowitz mean-variance optimisation**
   (Ledoit-Wolf shrinkage covariance, position limits),
4. stores predictions, weights and model versions, and
5. serves a public **Streamlit** dashboard tracking live out-of-sample performance vs an
   equal-weight benchmark.


## Architecture

```mermaid
flowchart LR
    YF[(Yahoo Finance)] --> P["Daily pipeline<br/>GitHub Actions"]
    P -->|writer role| DB[(Neon Postgres)]
    DB -->|read-only role| APP[Streamlit dashboard]
```

Full details and design decisions: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results

_Fill in from `notebooks/02_model_experiments.ipynb`:_

| Model | RMSE | Directional accuracy | IC |
|---|---|---|---|
| Zero return | | | |
| Historical mean | | | |
| LightGBM | | | |

## Tech stack

Python 3.12 · uv · pandas · scikit-learn · LightGBM · SciPy · SQLAlchemy · PostgreSQL (Neon) ·
Streamlit · Plotly · pytest · ruff · GitHub Actions

## Project structure

```
configs/       non-secret configuration (tickers, model + optimiser params)
sql/           database schema, views, read-only role
src/portfolio_opt/
  data/        ingestion + validation
  db/          engine + all SQL reads/writes
  features/    feature panel + forward-return target
  models/      baselines, LightGBM (v2: ARIMA, Prophet)
  evaluation/  walk-forward CV, metrics, backtest
  optimisation/ covariance + mean-variance optimiser
  pipelines/   backfill + daily entry points
app/           Streamlit dashboard (read-only)
tests/         pytest suite (SQLite in-memory, synthetic data)
notebooks/     EDA + model experiments
```

## Run it yourself

```bash
uv sync
cp .env.example .env              # add your Postgres URL
uv run python -m portfolio_opt.db.init_db
uv run python -m portfolio_opt.pipelines.backfill
uv run python -m portfolio_opt.pipelines.daily
uv run streamlit run app/streamlit_app.py
```

Full setup (database, secrets, deployment): [docs/SETUP.md](docs/SETUP.md) ·
Roadmap: [docs/ROADMAP.md](docs/ROADMAP.md)
