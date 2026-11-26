-- =============================================================================
-- 002_views.sql : read models for the dashboard.
-- The Streamlit app ONLY queries these views (and prices), so the SQL logic
-- lives in one place and the dashboard stays thin.
-- Portable: Postgres has no "CREATE VIEW IF NOT EXISTS" and SQLite has no
-- "CREATE OR REPLACE VIEW", so we DROP (dependents first) and re-CREATE.
-- =============================================================================

DROP VIEW IF EXISTS v_portfolio_daily_returns;
DROP VIEW IF EXISTS v_prediction_accuracy;
DROP VIEW IF EXISTS v_daily_returns;
DROP VIEW IF EXISTS v_latest_weights;

-- Weights from the most recent pipeline run, for every strategy.
CREATE VIEW v_latest_weights AS
SELECT w.as_of_date,
       w.ticker,
       w.strategy,
       w.weight
FROM portfolio_weights AS w
WHERE w.as_of_date = (SELECT MAX(as_of_date) FROM portfolio_weights);

-- Realised simple daily return per ticker using the LAG window function.
CREATE VIEW v_daily_returns AS
SELECT date,
       ticker,
       adj_close,
       adj_close / LAG(adj_close) OVER (PARTITION BY ticker ORDER BY date) - 1.0 AS daily_return
FROM prices;

-- Predicted vs realised forward return. INNER JOINs keep only "matured"
-- predictions (target_date has arrived and its price is in the table).
CREATE VIEW v_prediction_accuracy AS
SELECT p.as_of_date,
       p.target_date,
       p.ticker,
       p.model_name,
       p.predicted_return,
       pt.adj_close / p0.adj_close - 1.0 AS realised_return,
       CASE WHEN (p.predicted_return > 0) = (pt.adj_close > p0.adj_close)
            THEN 1 ELSE 0 END AS direction_correct
FROM predictions AS p
JOIN prices AS p0 ON p0.ticker = p.ticker AND p0.date = p.as_of_date
JOIN prices AS pt ON pt.ticker = p.ticker AND pt.date = p.target_date;

-- Daily portfolio return per strategy: weights decided at the close of
-- as_of_date are held over the NEXT trading day (LEAD), avoiding look-ahead.
CREATE VIEW v_portfolio_daily_returns AS
WITH next_day AS (
    SELECT ticker,
           date,
           LEAD(date)         OVER (PARTITION BY ticker ORDER BY date) AS next_date,
           LEAD(daily_return) OVER (PARTITION BY ticker ORDER BY date) AS next_return
    FROM v_daily_returns
)
SELECT w.strategy,
       n.next_date                       AS date,
       SUM(w.weight * n.next_return)     AS portfolio_return
FROM portfolio_weights AS w
JOIN next_day AS n ON n.ticker = w.ticker AND n.date = w.as_of_date
WHERE n.next_return IS NOT NULL
GROUP BY w.strategy, n.next_date;
