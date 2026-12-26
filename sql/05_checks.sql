-- 05_checks.sql: Cross-layer grain, sum, translation conflict, and semantic reconciliation checks
-- Parameterized by current_setting('copilot.batch_id', true) or latest batch

DO $$
DECLARE
    v_batch_id VARCHAR(64);
    v_raw_orders BIGINT;
    v_fact_orders BIGINT;
    v_raw_goods NUMERIC(16, 2);
    v_fact_goods NUMERIC(16, 2);
    v_raw_payments NUMERIC(16, 2);
    v_fact_payments NUMERIC(16, 2);
    v_trans_conflicts BIGINT;
    v_sem_mismatch BIGINT;
BEGIN
    v_batch_id := NULLIF(current_setting('copilot.batch_id', true), '');
    IF v_batch_id IS NULL THEN
        SELECT batch_id INTO v_batch_id
        FROM audit.batch
        ORDER BY updated_at DESC, created_at DESC
        LIMIT 1;
    END IF;

    IF v_batch_id IS NULL THEN
        RAISE EXCEPTION 'CHECK_FAILED: No batch found in audit.batch';
    END IF;

    -- 1. Category translation conflict check (same Portuguese key mapped to >1 English names)
    SELECT COUNT(*) INTO v_trans_conflicts
    FROM (
        SELECT product_category_name
        FROM raw.category_translation
        WHERE batch_id = v_batch_id
        GROUP BY product_category_name
        HAVING COUNT(DISTINCT product_category_name_english) > 1
    ) t;
    IF v_trans_conflicts > 0 THEN
        RAISE EXCEPTION 'CHECK_FAILED: category_translation conflict count=%', v_trans_conflicts;
    END IF;

    -- 2. Grain check: raw.orders count == dw.fact_order count
    SELECT COUNT(*) INTO v_raw_orders FROM raw.orders WHERE batch_id = v_batch_id;
    SELECT COUNT(*) INTO v_fact_orders FROM dw.fact_order WHERE batch_id = v_batch_id;
    IF v_raw_orders <> v_fact_orders THEN
        RAISE EXCEPTION 'CHECK_FAILED: order grain mismatch raw=% fact=%', v_raw_orders, v_fact_orders;
    END IF;

    -- 3. Goods total check: raw.order_items price sum == dw.fact_order goods_brl sum
    SELECT COALESCE(SUM(price), 0.00) INTO v_raw_goods FROM raw.order_items WHERE batch_id = v_batch_id;
    SELECT COALESCE(SUM(goods_brl), 0.00) INTO v_fact_goods FROM dw.fact_order WHERE batch_id = v_batch_id;
    IF v_raw_goods <> v_fact_goods THEN
        RAISE EXCEPTION 'CHECK_FAILED: goods_brl mismatch raw=% fact=%', v_raw_goods, v_fact_goods;
    END IF;

    -- 4. Payment total check: raw.order_payments sum == dw.fact_order payment_total_brl sum
    SELECT COALESCE(SUM(payment_value), 0.00) INTO v_raw_payments FROM raw.order_payments WHERE batch_id = v_batch_id;
    SELECT COALESCE(SUM(payment_total_brl), 0.00) INTO v_fact_payments FROM dw.fact_order WHERE batch_id = v_batch_id;
    IF v_raw_payments <> v_fact_payments THEN
        RAISE EXCEPTION 'CHECK_FAILED: payment_total_brl mismatch raw=% fact=%', v_raw_payments, v_fact_payments;
    END IF;

    -- 5. Semantic view monthly equality check (state view vs category view vs fact_order)
    WITH st AS (
        SELECT month, SUM(order_count) AS oc, SUM(delivered_count) AS dc, SUM(late_count) AS lc, SUM(gmv_brl) AS gmv
        FROM sem.v_monthly_state
        GROUP BY month
    ),
    cat AS (
        SELECT month, SUM(order_count) AS oc, SUM(delivered_count) AS dc, SUM(late_count) AS lc, SUM(gmv_brl) AS gmv
        FROM sem.v_monthly_category
        GROUP BY month
    )
    SELECT COUNT(*) INTO v_sem_mismatch
    FROM st FULL OUTER JOIN cat USING (month)
    WHERE st.oc IS DISTINCT FROM cat.oc
       OR st.dc IS DISTINCT FROM cat.dc
       OR st.lc IS DISTINCT FROM cat.lc
       OR st.gmv IS DISTINCT FROM cat.gmv;

    IF v_sem_mismatch > 0 THEN
        RAISE EXCEPTION 'CHECK_FAILED: semantic view monthly mismatch rows=%', v_sem_mismatch;
    END IF;
END
$$;
