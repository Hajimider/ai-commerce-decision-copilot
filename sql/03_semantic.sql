-- 03_semantic.sql: Published semantic views (single latest accepted batch, decimal denominators)

CREATE OR REPLACE VIEW sem.v_monthly_state AS
WITH latest_batch AS (
    SELECT batch_id, as_of
    FROM audit.batch
    WHERE check_status = 'passed' AND published = TRUE
    ORDER BY updated_at DESC, created_at DESC
    LIMIT 1
)
SELECT
    f.purchase_month_str AS month,
    f.customer_state AS state,
    COUNT(*)::NUMERIC(14, 0) AS order_count,
    SUM(
        CASE
            WHEN f.order_status = 'delivered'
             AND f.order_delivered_customer_date IS NOT NULL
             AND f.order_estimated_delivery_date IS NOT NULL
             AND f.order_delivered_customer_date >= f.order_purchase_timestamp
             AND f.order_estimated_delivery_date::DATE >= f.order_purchase_timestamp::DATE
             AND f.order_delivered_customer_date <= lb.as_of
            THEN 1 ELSE 0
        END
    )::NUMERIC(14, 0) AS delivered_count,
    SUM(
        CASE
            WHEN f.order_status = 'delivered'
             AND f.order_delivered_customer_date IS NOT NULL
             AND f.order_estimated_delivery_date IS NOT NULL
             AND f.order_delivered_customer_date >= f.order_purchase_timestamp
             AND f.order_estimated_delivery_date::DATE >= f.order_purchase_timestamp::DATE
             AND f.order_delivered_customer_date <= lb.as_of
             AND f.order_delivered_customer_date::DATE > f.order_estimated_delivery_date::DATE
            THEN 1 ELSE 0
        END
    )::NUMERIC(14, 0) AS late_count,
    ROUND(COALESCE(SUM(f.goods_brl), 0.00), 2)::NUMERIC(16, 2) AS gmv_brl
FROM dw.fact_order AS f
JOIN latest_batch AS lb
  ON lb.batch_id = f.batch_id
GROUP BY f.purchase_month_str, f.customer_state;

CREATE OR REPLACE VIEW sem.v_monthly_category AS
WITH latest_batch AS (
    SELECT batch_id, as_of
    FROM audit.batch
    WHERE check_status = 'passed' AND published = TRUE
    ORDER BY updated_at DESC, created_at DESC
    LIMIT 1
)
SELECT
    f.purchase_month_str AS month,
    f.primary_category AS category,
    COUNT(*)::NUMERIC(14, 0) AS order_count,
    SUM(
        CASE
            WHEN f.order_status = 'delivered'
             AND f.order_delivered_customer_date IS NOT NULL
             AND f.order_estimated_delivery_date IS NOT NULL
             AND f.order_delivered_customer_date >= f.order_purchase_timestamp
             AND f.order_estimated_delivery_date::DATE >= f.order_purchase_timestamp::DATE
             AND f.order_delivered_customer_date <= lb.as_of
            THEN 1 ELSE 0
        END
    )::NUMERIC(14, 0) AS delivered_count,
    SUM(
        CASE
            WHEN f.order_status = 'delivered'
             AND f.order_delivered_customer_date IS NOT NULL
             AND f.order_estimated_delivery_date IS NOT NULL
             AND f.order_delivered_customer_date >= f.order_purchase_timestamp
             AND f.order_estimated_delivery_date::DATE >= f.order_purchase_timestamp::DATE
             AND f.order_delivered_customer_date <= lb.as_of
             AND f.order_delivered_customer_date::DATE > f.order_estimated_delivery_date::DATE
            THEN 1 ELSE 0
        END
    )::NUMERIC(14, 0) AS late_count,
    ROUND(COALESCE(SUM(f.goods_brl), 0.00), 2)::NUMERIC(16, 2) AS gmv_brl
FROM dw.fact_order AS f
JOIN latest_batch AS lb
  ON lb.batch_id = f.batch_id
GROUP BY f.purchase_month_str, f.primary_category;
