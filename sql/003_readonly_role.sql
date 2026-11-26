-- =============================================================================
-- 003_readonly_role.sql : SELECT-only role for the public dashboard.
--
-- Postgres-only and run ONCE, MANUALLY, in the Neon console SQL editor
-- (init_db does NOT run this file).
--
-- 1. Replace CHANGE_ME with a strong password IN THE SQL EDITOR ONLY.
--    Do NOT save the real password back into this file / git.
-- 2. Build DATABASE_URL_READONLY from it and put it in Streamlit Cloud secrets.
--
-- Why: the dashboard is public. If its credentials ever leak, an attacker can
-- only read data, never modify or delete it (principle of least privilege).
-- =============================================================================

CREATE ROLE dashboard_reader WITH LOGIN PASSWORD 'CHANGE_ME';

GRANT CONNECT ON DATABASE neondb TO dashboard_reader;
GRANT USAGE ON SCHEMA public TO dashboard_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO dashboard_reader;  -- includes views

-- Tables/views created later by the owner role are readable automatically.
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO dashboard_reader;
