-- 04_grants.sql: Least-privilege role isolation & PUBLIC privilege lockdown

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'copilot_query') THEN
        CREATE ROLE copilot_query NOLOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'copilot_train') THEN
        CREATE ROLE copilot_train NOLOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'copilot_attribution') THEN
        CREATE ROLE copilot_attribution NOLOGIN NOINHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE;
    END IF;
END
$$;

-- Lock down PUBLIC inheritance on all application schemas and database temp/create
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA raw, dw, ml, sem, audit FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA raw, dw, ml, sem, audit FROM PUBLIC;

-- 1. copilot_query: ONLY USAGE on sem + SELECT on the 2 published semantic views
REVOKE ALL ON SCHEMA raw, dw, ml, audit FROM copilot_query;
GRANT USAGE ON SCHEMA sem TO copilot_query;
GRANT SELECT ON sem.v_monthly_state, sem.v_monthly_category TO copilot_query;

-- 2. copilot_attribution: ONLY USAGE on sem + SELECT on semantic views (fixed parameterized SQL only)
REVOKE ALL ON SCHEMA raw, dw, ml, audit FROM copilot_attribution;
GRANT USAGE ON SCHEMA sem TO copilot_attribution;
GRANT SELECT ON sem.v_monthly_state, sem.v_monthly_category TO copilot_attribution;

-- 3. copilot_train: ONLY USAGE on ml/audit + SELECT on ml views and audit.batch
REVOKE ALL ON SCHEMA raw, dw, sem FROM copilot_train;
GRANT USAGE ON SCHEMA ml, audit TO copilot_train;
GRANT SELECT ON ml.v_purchase_features, ml.v_delay_label, audit.batch TO copilot_train;
