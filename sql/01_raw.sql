-- 01_raw.sql: Schemas, audit tables, and 9 Olist raw landing tables (PostgreSQL 18)

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS dw;
CREATE SCHEMA IF NOT EXISTS ml;
CREATE SCHEMA IF NOT EXISTS sem;
CREATE SCHEMA IF NOT EXISTS audit;

CREATE TABLE IF NOT EXISTS audit.batch (
    batch_id        VARCHAR(64) PRIMARY KEY,
    source          VARCHAR(32) NOT NULL CHECK (source IN ('olist_csv', 'demo')),
    source_hash     VARCHAR(64) NOT NULL,
    table_counts    JSONB NOT NULL,
    as_of           TIMESTAMP NOT NULL,
    check_status    VARCHAR(32) NOT NULL CHECK (check_status IN ('pending', 'passed', 'failed')),
    published       BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit.query_log (
    id              BIGSERIAL PRIMARY KEY,
    trace_id        VARCHAR(64) NOT NULL,
    intent_hash     VARCHAR(64) NOT NULL,
    query_hash      VARCHAR(64) NOT NULL,
    policy_version  VARCHAR(32) NOT NULL,
    decision        VARCHAR(32) NOT NULL CHECK (decision IN ('allow', 'deny', 'clarify', 'error')),
    reason_code     VARCHAR(64) NOT NULL,
    row_count       INTEGER NOT NULL DEFAULT 0,
    elapsed_ms      NUMERIC(12, 2) NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 1. raw.customers
CREATE TABLE IF NOT EXISTS raw.customers (
    batch_id                    VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    source_row_num              BIGINT NOT NULL,
    customer_id                 VARCHAR(64) NOT NULL,
    customer_unique_id          VARCHAR(64) NOT NULL,
    customer_zip_code_prefix    VARCHAR(16),
    customer_city               VARCHAR(128),
    customer_state              VARCHAR(16),
    PRIMARY KEY (batch_id, customer_id)
);

-- 2. raw.sellers
CREATE TABLE IF NOT EXISTS raw.sellers (
    batch_id                    VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    source_row_num              BIGINT NOT NULL,
    seller_id                   VARCHAR(64) NOT NULL,
    seller_zip_code_prefix      VARCHAR(16),
    seller_city                 VARCHAR(128),
    seller_state                VARCHAR(16),
    PRIMARY KEY (batch_id, seller_id)
);

-- 3. raw.orders
CREATE TABLE IF NOT EXISTS raw.orders (
    batch_id                        VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    source_row_num                  BIGINT NOT NULL,
    order_id                        VARCHAR(64) NOT NULL,
    customer_id                     VARCHAR(64) NOT NULL,
    order_status                    VARCHAR(32) NOT NULL,
    order_purchase_timestamp        TIMESTAMP,
    order_approved_at               TIMESTAMP,
    order_delivered_carrier_date    TIMESTAMP,
    order_delivered_customer_date   TIMESTAMP,
    order_estimated_delivery_date   TIMESTAMP,
    PRIMARY KEY (batch_id, order_id)
);

-- 4. raw.order_items (keeps source row number; never cross-joined with payments/reviews)
CREATE TABLE IF NOT EXISTS raw.order_items (
    batch_id            VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    source_row_num      BIGINT NOT NULL,
    order_id            VARCHAR(64) NOT NULL,
    order_item_id       INTEGER NOT NULL,
    product_id          VARCHAR(64) NOT NULL,
    seller_id           VARCHAR(64) NOT NULL,
    shipping_limit_date TIMESTAMP,
    price               NUMERIC(12, 2) NOT NULL,
    freight_value       NUMERIC(12, 2) NOT NULL,
    PRIMARY KEY (batch_id, source_row_num)
);
CREATE INDEX IF NOT EXISTS idx_raw_order_items_batch_order ON raw.order_items (batch_id, order_id);

-- 5. raw.order_payments
CREATE TABLE IF NOT EXISTS raw.order_payments (
    batch_id                VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    source_row_num          BIGINT NOT NULL,
    order_id                VARCHAR(64) NOT NULL,
    payment_sequential      INTEGER NOT NULL,
    payment_type            VARCHAR(32) NOT NULL,
    payment_installments    INTEGER,
    payment_value           NUMERIC(12, 2) NOT NULL,
    PRIMARY KEY (batch_id, source_row_num)
);
CREATE INDEX IF NOT EXISTS idx_raw_order_payments_batch_order ON raw.order_payments (batch_id, order_id);

-- 6. raw.order_reviews
CREATE TABLE IF NOT EXISTS raw.order_reviews (
    batch_id                VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    source_row_num          BIGINT NOT NULL,
    review_id               VARCHAR(64) NOT NULL,
    order_id                VARCHAR(64) NOT NULL,
    review_score            INTEGER,
    review_comment_title    TEXT,
    review_comment_message  TEXT,
    review_creation_date    TIMESTAMP,
    review_answer_timestamp TIMESTAMP,
    PRIMARY KEY (batch_id, source_row_num)
);
CREATE INDEX IF NOT EXISTS idx_raw_order_reviews_batch_order ON raw.order_reviews (batch_id, order_id);

-- 7. raw.products
CREATE TABLE IF NOT EXISTS raw.products (
    batch_id                    VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    source_row_num              BIGINT NOT NULL,
    product_id                  VARCHAR(64) NOT NULL,
    product_category_name       VARCHAR(128),
    product_name_lenght         DOUBLE PRECISION,
    product_description_lenght  DOUBLE PRECISION,
    product_photos_qty          DOUBLE PRECISION,
    product_weight_g            DOUBLE PRECISION,
    product_length_cm           DOUBLE PRECISION,
    product_height_cm           DOUBLE PRECISION,
    product_width_cm            DOUBLE PRECISION,
    PRIMARY KEY (batch_id, product_id)
);

-- 8. raw.category_translation
CREATE TABLE IF NOT EXISTS raw.category_translation (
    batch_id                        VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    source_row_num                  BIGINT NOT NULL,
    product_category_name           VARCHAR(128) NOT NULL,
    product_category_name_english   VARCHAR(128) NOT NULL,
    PRIMARY KEY (batch_id, source_row_num)
);

-- 9. raw.geolocation (quality check only; never directly joined to fact_order by zip)
CREATE TABLE IF NOT EXISTS raw.geolocation (
    batch_id                    VARCHAR(64) NOT NULL REFERENCES audit.batch(batch_id) ON DELETE CASCADE,
    source_row_num              BIGINT NOT NULL,
    geolocation_zip_code_prefix VARCHAR(16) NOT NULL,
    geolocation_lat             DOUBLE PRECISION,
    geolocation_lng             DOUBLE PRECISION,
    geolocation_city            VARCHAR(128),
    geolocation_state           VARCHAR(16),
    PRIMARY KEY (batch_id, source_row_num)
);
