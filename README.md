# ML-driven Portfolio Optimisation

[![CI](https://github.com/tedis1212/stock-portofolio-project/actions/workflows/ci.yml/badge.svg)](https://github.com/tedis1212/stock-portofolio-project/actions/workflows/ci.yml)
[![Daily pipeline](https://github.com/tedis1212/stock-portofolio-project/actions/workflows/daily.yml/badge.svg)](https://github.com/tedis1212/stock-portofolio-project/actions/workflows/daily.yml)

**Live dashboard:** <https://stock-portofolio-project-c2tn6v99terjna9jwek4xi.streamlit.app/> ·
updated every US trading day by GitHub Actions

![Dashboard home: today's mean-variance weights next to the equal-weight benchmark](assets/dashboard_home.png)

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

## Results

Walk-forward cross-validation on 10 US large caps (AAPL, MSFT, NVDA, AMZN, GOOGL, META, JPM, XOM,
JNJ, PG), 2018-04 to 2026-11, 21,700 (date, ticker) rows, target = forward 5-trading-day return.
Expanding window, 5 folds of 63 test days, a 5-day gap between train and test.
Source: [notebooks/02_model_experiments.ipynb](notebooks/02_model_experiments.ipynb).

| Model | RMSE | MAE | Directional accuracy | IC (5 folds, latest ~15 months) | Mean IC (12 folds, ~3 years) |
|---|---|---|---|---|---|
| Zero return | **0.0426** | **0.0314** | n/a (always predicts 0) | n/a | n/a |
| Historical mean (252 d) | 0.0430 | 0.0316 | 52.1% | -0.031 | **0.032** (t = 1.3) |
| LightGBM (pooled panel) | 0.0429 | 0.0317 | **52.8%** | -0.016 | 0.023 (t = 1.3) |

IC = mean daily Spearman rank correlation between predicted and realised returns across the 10
stocks. Base rate: stocks rose in 56% of 5-day windows.

**What this says:**

* **No model beats "predict no move" on squared error.** The target's standard deviation (4.4%)
  is about ten times its mean (0.5%), so any signal you add also adds noise.
* **The ranking signal is weak and unstable.** Over ~3 years both learned models have a small
  positive mean IC, but the t-statistics are about 1.3, LightGBM is positive in only half the
  folds, and the most recent folds are negative for both.
* **Hyper-parameters don't matter here.** A 3 x 3 grid over `num_leaves` and `min_child_samples`
  spans mean IC 0.023-0.034, less than one standard error, so the config was left unchanged
  instead of tuning to CV noise.

The headline: **daily large-cap returns are close to unpredictable from price-only features**, and
this project measures that instead of hiding it. That is why all three candidates are retrained
and logged every day: the dashboard's live, truly out-of-sample record is the real test, and the
30% position cap keeps a weak forecast from producing an extreme portfolio.

## Dashboard

![Portfolio page: allocation, normalised prices of the holdings, latest weights](assets/dashboard_portfolio.png)

The dashboard is read-only: it queries SQL views with a `SELECT`-only database role and never
imports the ML code, so a model change can't break it.

## Design decisions

1. **Pipeline writes, dashboard reads.** The two halves share nothing but the database. They
   deploy independently, and the public app connects with a read-only role (least privilege).
2. **Idempotent jobs.** Natural primary keys plus `INSERT ... ON CONFLICT` upserts: re-running the
   backfill or retrying a failed GitHub Action never duplicates data.
3. **Leakage-safe by construction.** Features use only data up to each day's close (a unit test
   checks that appending future prices doesn't change any past feature), and walk-forward CV leaves a
   gap equal to the 5-day horizon, so overlapping targets can't leak across the split. Random
   K-fold would be wrong for time series.
4. **Baselines first, reported honestly.** Zero return and historical mean run every day next to
   LightGBM, so "does ML add value?" has a live answer, not just a backtest.
5. **One pooled model.** A single LightGBM across all tickers gets 10x the data of per-stock
   models and learns shared patterns; IC (cross-sectional ranking) is the metric that matters for
   allocation, not RMSE.
6. **Robust optimiser inputs.** Ledoit-Wolf shrinkage covariance (a sample covariance of 10 stocks
   is noisy), scaled to the same 5-day horizon as the forecasts; long-only with a 30% cap.
7. **Reproducible without paid tools.** Each daily model writes a `model_runs` row with the git
   SHA, parameters and CV metrics; `uv.lock` pins every dependency; config lives in git.
8. **Zero cost.** GitHub Actions (public repo), Neon free-tier Postgres, Streamlit Community Cloud.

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

The dashboard reads `DATABASE_URL_READONLY` from `.streamlit/secrets.toml`
(template: `.streamlit/secrets.toml.example`); the read-only role is created by
`sql/003_readonly_role.sql`.

## Roadmap

* **v1.x:** live Model Performance + Track Record pages, strategy backtest with transaction
  costs, cross-sectional rank features, exchange holiday calendar.
* **v2:** ARIMA / Prophet in the same comparison table, Optuna + MLflow, drift monitoring,
  Docker.
