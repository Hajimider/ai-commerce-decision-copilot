-- 02_star.sql: Star schema dimensions, pre-aggregated order bridges, fact_order, and ML views

CREATE TABLE IF NOT EXISTS dw.dim_customer (
    batch_id                    VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    customer_id                 VARCHAR(64) NOT NULL,
    customer_unique_id          VARCHAR(64) NOT NULL,
    customer_zip_code_prefix    VARCHAR(16),
    customer_city               VARCHAR(128),
    customer_state              VARCHAR(16) NOT NULL DEFAULT 'UNKNOWN',
    PRIMARY KEY (batch_id, customer_id)
);

CREATE TABLE IF NOT EXISTS dw.dim_seller (
    batch_id                    VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    seller_id                   VARCHAR(64) NOT NULL,
    seller_zip_code_prefix      VARCHAR(16),
    seller_city                 VARCHAR(128),
    seller_state                VARCHAR(16) NOT NULL DEFAULT 'UNKNOWN',
    PRIMARY KEY (batch_id, seller_id)
);

CREATE TABLE IF NOT EXISTS dw.dim_product (
    batch_id                    VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    product_id                  VARCHAR(64) NOT NULL,
    raw_category_name           VARCHAR(128),
    category                    VARCHAR(128) NOT NULL DEFAULT 'UNKNOWN',
    PRIMARY KEY (batch_id, product_id)
);

CREATE TABLE IF NOT EXISTS dw.item_by_order (
    batch_id                VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    order_id                VARCHAR(64) NOT NULL,
    item_count              INTEGER NOT NULL,
    seller_count            INTEGER NOT NULL,
    goods_brl               NUMERIC(14, 2) NOT NULL,
    freight_brl             NUMERIC(14, 2) NOT NULL,
    primary_category        VARCHAR(128) NOT NULL DEFAULT 'UNKNOWN',
    primary_seller_id       VARCHAR(64),
    primary_seller_state    VARCHAR(16) NOT NULL DEFAULT 'UNKNOWN',
    PRIMARY KEY (batch_id, order_id)
);

CREATE TABLE IF NOT EXISTS dw.payment_by_order (
    batch_id                VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    order_id                VARCHAR(64) NOT NULL,
    payment_count           INTEGER NOT NULL,
    payment_total_brl       NUMERIC(14, 2) NOT NULL,
    PRIMARY KEY (batch_id, order_id)
);

CREATE TABLE IF NOT EXISTS dw.review_by_order (
    batch_id                VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    order_id                VARCHAR(64) NOT NULL,
    review_count            INTEGER NOT NULL,
    avg_review_score        NUMERIC(6, 2),
    PRIMARY KEY (batch_id, order_id)
);

CREATE TABLE IF NOT EXISTS dw.fact_order (
    batch_id                        VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    order_id                        VARCHAR(64) NOT NULL,
    customer_id                     VARCHAR(64) NOT NULL,
    order_status                    VARCHAR(32) NOT NULL,
    order_purchase_timestamp        TIMESTAMP NOT NULL,
    purchase_month_str              CHAR(7) NOT NULL,
    order_estimated_delivery_date   TIMESTAMP,
    order_delivered_customer_date   TIMESTAMP,
    customer_state                  VARCHAR(16) NOT NULL DEFAULT 'UNKNOWN',
    primary_seller_state            VARCHAR(16) NOT NULL DEFAULT 'UNKNOWN',
    primary_category                VARCHAR(128) NOT NULL DEFAULT 'UNKNOWN',
    item_count                      INTEGER NOT NULL DEFAULT 0,
    seller_count                    INTEGER NOT NULL DEFAULT 0,
    goods_brl                       NUMERIC(14, 2) NOT NULL DEFAULT 0.00,
    freight_brl                     NUMERIC(14, 2) NOT NULL DEFAULT 0.00,
    promised_days                   INTEGER,
    has_items                       BOOLEAN NOT NULL DEFAULT FALSE,
    payment_total_brl               NUMERIC(14, 2) NOT NULL DEFAULT 0.00,
    review_count                    INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (batch_id, order_id)
);
CREATE INDEX IF NOT EXISTS idx_dw_fact_order_batch_month ON dw.fact_order (batch_id, purchase_month_str);

-- ML feature view: strictly exposes locating keys, split timestamp, and Section 3.1 whitelist ONLY
CREATE OR REPLACE VIEW ml.v_purchase_features AS
SELECT
    f.batch_id,
    f.order_id,
    f.order_purchase_timestamp,
    EXTRACT(MONTH FROM f.order_purchase_timestamp)::INTEGER AS purchase_month,
    EXTRACT(ISODOW FROM f.order_purchase_timestamp)::INTEGER - 1 AS purchase_weekday,
    EXTRACT(HOUR FROM f.order_purchase_timestamp)::INTEGER AS purchase_hour,
    f.customer_state,
    f.primary_seller_state,
    f.primary_category,
    f.item_count,
    f.seller_count,
    f.goods_brl,
    f.freight_brl,
    f.promised_days
FROM dw.fact_order AS f;

-- ML label view: readable only by training/scoring roles, never by copilot_query
CREATE OR REPLACE VIEW ml.v_delay_label AS
SELECT
    f.batch_id,
    f.order_id,
    CASE
        WHEN f.order_status = 'delivered'
         AND f.order_delivered_customer_date IS NOT NULL
         AND f.order_estimated_delivery_date IS NOT NULL
         AND f.order_delivered_customer_date >= f.order_purchase_timestamp
         AND f.order_estimated_delivery_date::DATE >= f.order_purchase_timestamp::DATE
         AND f.order_delivered_customer_date <= b.as_of
        THEN CASE
            WHEN f.order_delivered_customer_date::DATE > f.order_estimated_delivery_date::DATE THEN 1
            ELSE 0
        END
        ELSE NULL
    END AS label,
    f.order_delivered_customer_date AS observed_at,
    CASE
        WHEN f.order_status = 'canceled' THEN 'canceled'
        WHEN f.order_status <> 'delivered' OR f.order_delivered_customer_date IS NULL THEN 'not_delivered'
        WHEN f.order_estimated_delivery_date IS NULL THEN 'missing_estimated_date'
        WHEN f.order_delivered_customer_date < f.order_purchase_timestamp
          OR f.order_estimated_delivery_date::DATE < f.order_purchase_timestamp::DATE THEN 'timestamp_inconsistent'
        WHEN f.order_delivered_customer_date > b.as_of THEN 'right_censored'
        ELSE 'eligible'
    END AS exclusion_reason
FROM dw.fact_order AS f
JOIN audit.batch AS b
  ON b.batch_id = f.batch_id;
