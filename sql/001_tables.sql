-- =============================================================================
-- 001_tables.sql : core tables.
-- Applied by `uv run python -m portfolio_opt.db.init_db`.
-- Written in PORTABLE SQL so it runs on Postgres (Neon) AND SQLite (unit tests).
-- Every CREATE uses IF NOT EXISTS, so re-running the script is safe (idempotent).
-- =============================================================================

-- Raw daily OHLCV prices, one row per (date, ticker). Natural primary key means
-- the same day can never be stored twice -> upserts are idempotent.
CREATE TABLE IF NOT EXISTS prices (
    date        DATE             NOT NULL,
    ticker      TEXT             NOT NULL,
    open        DOUBLE PRECISION,
    high        DOUBLE PRECISION,
    low         DOUBLE PRECISION,
    close       DOUBLE PRECISION,
    adj_close   DOUBLE PRECISION NOT NULL,
    volume      BIGINT,
    ingested_at TIMESTAMP        DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (date, ticker)
);

CREATE INDEX IF NOT EXISTS idx_prices_ticker_date ON prices (ticker, date);

-- One row per model trained by a pipeline run: the "model version" record.
-- Lets you trace every prediction back to the exact code (git_sha) and params.
CREATE TABLE IF NOT EXISTS model_runs (
    run_id          TEXT      PRIMARY KEY,           -- uuid4 generated in Python
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    as_of_date      DATE      NOT NULL,              -- market date the run is for
    model_name      TEXT      NOT NULL,              -- e.g. 'lightgbm', 'historical_mean'
    git_sha         TEXT,                            -- code version that produced it
    params_json     TEXT,                            -- model hyper-parameters as JSON
    train_start     DATE,
    train_end       DATE,
    n_train_rows    INTEGER,
    cv_metrics_json TEXT                             -- walk-forward CV metrics as JSON
);

-- Forecasted forward return per ticker, per model, per day.
CREATE TABLE IF NOT EXISTS predictions (
    as_of_date       DATE             NOT NULL,      -- date the features were observed
    target_date      DATE             NOT NULL,      -- as_of_date + horizon business days
    ticker           TEXT             NOT NULL,
    model_name       TEXT             NOT NULL,
    predicted_return DOUBLE PRECISION NOT NULL,
    run_id           TEXT             REFERENCES model_runs (run_id),
    PRIMARY KEY (as_of_date, ticker, model_name)
);

-- Portfolio weights per day and strategy ('mean_variance', 'equal_weight', ...).
CREATE TABLE IF NOT EXISTS portfolio_weights (
    as_of_date DATE             NOT NULL,
    ticker     TEXT             NOT NULL,
    strategy   TEXT             NOT NULL,
    weight     DOUBLE PRECISION NOT NULL,
    run_id     TEXT             REFERENCES model_runs (run_id), -- NULL for equal_weight
    PRIMARY KEY (as_of_date, ticker, strategy)
);
