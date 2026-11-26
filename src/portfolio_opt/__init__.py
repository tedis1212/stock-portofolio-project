"""portfolio_opt: daily return forecasting + mean-variance portfolio optimisation.

Package layout (data flows top to bottom, see docs/ARCHITECTURE.md):

    data/          fetch prices from yfinance, validate them
    db/            SQLAlchemy engine, schema init, all SQL reads/writes
    features/      turn prices into a (date, ticker) feature panel + target
    models/        forecasters sharing one interface (baselines, LightGBM, ...)
    evaluation/    walk-forward splits, metrics, backtests
    optimisation/  covariance estimation + mean-variance weights
    pipelines/     orchestration scripts run by GitHub Actions (backfill, daily)
"""

__version__ = "0.1.0"
