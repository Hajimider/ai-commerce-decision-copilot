"""Nine-table ingestion, star-schema transformation, reconciliation, and PG 18 loader."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from commerce_copilot.config import SQL_DIR, parse_db_url
from commerce_copilot.data.demo import DEMO_AS_OF, DEMO_SEED, generate_demo_tables

REAL_EXPECTED_TOTAL_ROWS = 1_550_922

OLIST_CSV_MAP: dict[str, str] = {
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
    "geolocation": "olist_geolocation_dataset.csv",
}

RAW_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "customers": (
        "customer_id",
        "customer_unique_id",
        "customer_zip_code_prefix",
        "customer_city",
        "customer_state",
    ),
    "sellers": (
        "seller_id",
        "seller_zip_code_prefix",
        "seller_city",
        "seller_state",
    ),
    "orders": (
        "order_id",
        "customer_id",
        "order_status",
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ),
    "order_items": (
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "shipping_limit_date",
        "price",
        "freight_value",
    ),
    "order_payments": (
        "order_id",
        "payment_sequential",
        "payment_type",
        "payment_installments",
        "payment_value",
    ),
    "order_reviews": (
        "review_id",
        "order_id",
        "review_score",
        "review_comment_title",
        "review_comment_message",
        "review_creation_date",
        "review_answer_timestamp",
    ),
    "products": (
        "product_id",
        "product_category_name",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ),
    "category_translation": (
        "product_category_name",
        "product_category_name_english",
    ),
    "geolocation": (
        "geolocation_zip_code_prefix",
        "geolocation_lat",
        "geolocation_lng",
        "geolocation_city",
        "geolocation_state",
    ),
}


class IngestionError(ValueError):
    """Raised when raw data validation, translation conflict, or reconciliation fails."""


@dataclass
class WarehouseSnapshot:
    """In-memory reconciled warehouse snapshot across dw, ml, and sem layers."""

    batch_id: str
    source: str
    source_hash: str
    as_of: datetime
    table_counts: dict[str, int]
    reconciliation: dict[str, Any]
    dim_customer: pd.DataFrame
    dim_seller: pd.DataFrame
    dim_product: pd.DataFrame
    item_by_order: pd.DataFrame
    payment_by_order: pd.DataFrame
    review_by_order: pd.DataFrame
    fact_order: pd.DataFrame
    ml_features: pd.DataFrame
    ml_labels: pd.DataFrame
    sem_monthly_state: pd.DataFrame
    sem_monthly_category: pd.DataFrame

    @property
    def snapshot_id(self) -> str:
        return self.batch_id


def _compute_source_hash(raw_tables: dict[str, pd.DataFrame]) -> str:
    h = hashlib.sha256()
    for name in sorted(OLIST_CSV_MAP):
        df = raw_tables[name]
        h.update(name.encode("utf-8"))
        h.update(str(len(df)).encode("utf-8"))
        h.update(",".join(df.columns).encode("utf-8"))
        if len(df) > 0:
            head_str = df.head(5).to_csv(index=False)
            tail_str = df.tail(5).to_csv(index=False)
            h.update(head_str.encode("utf-8"))
            h.update(tail_str.encode("utf-8"))
    return h.hexdigest()[:16]


def _normalize_str_series(series: pd.Series, default: str = "UNKNOWN") -> pd.Series:
    out = series.astype("string").str.strip()
    out = out.mask(out.isna() | (out == "") | (out.str.lower() == "nan"), default)
    return out.astype(str)


def _to_cents(series: pd.Series) -> int:
    total = Decimal("0.00")
    for val in series.dropna():
        total += Decimal(str(round(float(val), 2))).quantize(Decimal("0.01"))
    return int(total * 100)


def ingest_olist_csv_dir(
    raw_dir: Path,
    validate_total_rows: bool = True,
) -> dict[str, pd.DataFrame]:
    """Read-only load of the 9 Olist CSV files and verify 1,550,922 total data rows."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise IngestionError(f"OLIST_RAW_DIR does not exist or is not a directory: {raw_dir}")

    tables: dict[str, pd.DataFrame] = {}
    total_rows = 0
    for key, filename in OLIST_CSV_MAP.items():
        path = raw_dir / filename
        if not path.exists():
            raise IngestionError(f"Missing required Olist CSV file: {filename}")
        df = pd.read_csv(path, low_memory=False)
        expected_cols = list(RAW_TABLE_COLUMNS[key])
        missing_cols = [c for c in expected_cols if c not in df.columns]
        if missing_cols:
            raise IngestionError(f"Table {key} missing columns: {missing_cols}")
        tables[key] = df[expected_cols].copy()
        total_rows += len(df)

    if validate_total_rows and total_rows != REAL_EXPECTED_TOTAL_ROWS:
        raise IngestionError(
            f"Olist row count mismatch: expected {REAL_EXPECTED_TOTAL_ROWS}, got {total_rows}"
        )
    return tables


def build_warehouse_tables(
    raw_tables: dict[str, pd.DataFrame],
    batch_id: str | None = None,
    source: str = "demo",
    as_of: datetime | None = None,
) -> WarehouseSnapshot:
    """Transform 9 raw Olist tables into dw, ml, and sem layers with strict grain & sum checks."""
    missing_tables = [k for k in OLIST_CSV_MAP if k not in raw_tables]
    if missing_tables:
        raise IngestionError(f"Missing raw tables: {missing_tables}")

    source_hash = _compute_source_hash(raw_tables)
    eff_batch_id = batch_id or f"{source}_{source_hash[:12]}"

    customers = raw_tables["customers"].copy()
    sellers = raw_tables["sellers"].copy()
    orders = raw_tables["orders"].copy()
    items = raw_tables["order_items"].copy()
    payments = raw_tables["order_payments"].copy()
    reviews = raw_tables["order_reviews"].copy()
    products = raw_tables["products"].copy()
    translation = raw_tables["category_translation"].copy()
    geolocation = raw_tables["geolocation"].copy()

    # Check primary key uniqueness on orders, customers, sellers
    if orders["order_id"].duplicated().any():
        raise IngestionError("raw.orders contains duplicate order_id values.")
    if customers["customer_id"].duplicated().any():
        raise IngestionError("raw.customers contains duplicate customer_id values.")
    if sellers["seller_id"].duplicated().any():
        raise IngestionError("raw.sellers contains duplicate seller_id values.")

    # Check category translation conflicts (same PT name -> multiple distinct EN names)
    trans_clean = translation.dropna(
        subset=["product_category_name", "product_category_name_english"]
    ).copy()
    trans_clean["product_category_name"] = trans_clean["product_category_name"].astype(str).str.strip()
    trans_clean["product_category_name_english"] = (
        trans_clean["product_category_name_english"].astype(str).str.strip()
    )
    trans_conflicts = trans_clean.groupby("product_category_name")[
        "product_category_name_english"
    ].nunique()
    if (trans_conflicts > 1).any():
        bad_keys = sorted(trans_conflicts[trans_conflicts > 1].index.tolist())
        raise IngestionError(f"Category translation conflict for keys: {bad_keys}")
    trans_dedup = trans_clean.drop_duplicates(subset=["product_category_name"])

    # Determine as_of snapshot timestamp
    orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"])
    orders["order_estimated_delivery_date"] = pd.to_datetime(
        orders["order_estimated_delivery_date"], errors="coerce"
    )
    orders["order_delivered_customer_date"] = pd.to_datetime(
        orders["order_delivered_customer_date"], errors="coerce"
    )
    if as_of is None:
        if source == "demo":
            eff_as_of = DEMO_AS_OF
        else:
            max_ts = pd.concat(
                [orders["order_purchase_timestamp"], orders["order_delivered_customer_date"]]
            ).dropna().max()
            eff_as_of = pd.Timestamp(max_ts).to_pydatetime()
    else:
        eff_as_of = as_of

    # Dimensions
    dim_customer = customers.copy()
    dim_customer["customer_state"] = _normalize_str_series(dim_customer["customer_state"])
    dim_customer["batch_id"] = eff_batch_id

    dim_seller = sellers.copy()
    dim_seller["seller_state"] = _normalize_str_series(dim_seller["seller_state"])
    dim_seller["batch_id"] = eff_batch_id

    dim_product = products[["product_id", "product_category_name"]].copy()
    dim_product["raw_category_name"] = dim_product["product_category_name"]
    dim_product = dim_product.merge(
        trans_dedup, on="product_category_name", how="left"
    )
    dim_product["category"] = _normalize_str_series(dim_product["product_category_name_english"])
    dim_product = dim_product[["product_id", "raw_category_name", "category"]].copy()
    dim_product["batch_id"] = eff_batch_id

    # Pre-aggregate order_items to order grain (prevent fanout)
    items_num = items.copy()
    items_num["price"] = pd.to_numeric(items_num["price"], errors="coerce").fillna(0.0).round(2)
    items_num["freight_value"] = (
        pd.to_numeric(items_num["freight_value"], errors="coerce").fillna(0.0).round(2)
    )
    items_enriched = items_num.merge(
        dim_product[["product_id", "category"]], on="product_id", how="left"
    ).merge(
        dim_seller[["seller_id", "seller_state"]], on="seller_id", how="left"
    )
    items_enriched["category"] = _normalize_str_series(items_enriched["category"])
    items_enriched["seller_state"] = _normalize_str_series(items_enriched["seller_state"])

    if len(items_enriched) > 0:
        item_agg = (
            items_enriched.groupby("order_id", as_index=False)
            .agg(
                item_count=("order_item_id", "count"),
                seller_count=("seller_id", "nunique"),
                goods_brl=("price", "sum"),
                freight_brl=("freight_value", "sum"),
            )
        )
        item_agg["goods_brl"] = item_agg["goods_brl"].round(2)
        item_agg["freight_brl"] = item_agg["freight_brl"].round(2)

        # Primary category: highest goods_brl per order, tie-break ascending category code
        cat_sum = (
            items_enriched.groupby(["order_id", "category"], as_index=False)["price"]
            .sum()
            .sort_values(["order_id", "price", "category"], ascending=[True, False, True])
            .drop_duplicates(subset=["order_id"], keep="first")
            .rename(columns={"category": "primary_category"})[["order_id", "primary_category"]]
        )

        # Primary seller: highest goods_brl per order, tie-break ascending seller_id
        sel_sum = (
            items_enriched.groupby(["order_id", "seller_id", "seller_state"], as_index=False)["price"]
            .sum()
            .sort_values(["order_id", "price", "seller_id"], ascending=[True, False, True])
            .drop_duplicates(subset=["order_id"], keep="first")
            .rename(
                columns={
                    "seller_id": "primary_seller_id",
                    "seller_state": "primary_seller_state",
                }
            )[["order_id", "primary_seller_id", "primary_seller_state"]]
        )

        item_by_order = item_agg.merge(cat_sum, on="order_id", how="left").merge(
            sel_sum, on="order_id", how="left"
        )
    else:
        item_by_order = pd.DataFrame(
            columns=[
                "order_id",
                "item_count",
                "seller_count",
                "goods_brl",
                "freight_brl",
                "primary_category",
                "primary_seller_id",
                "primary_seller_state",
            ]
        )
    item_by_order["batch_id"] = eff_batch_id

    # Pre-aggregate order_payments to order grain
    payments_num = payments.copy()
    payments_num["payment_value"] = (
        pd.to_numeric(payments_num["payment_value"], errors="coerce").fillna(0.0).round(2)
    )
    if len(payments_num) > 0:
        payment_by_order = (
            payments_num.groupby("order_id", as_index=False)
            .agg(
                payment_count=("payment_sequential", "count"),
                payment_total_brl=("payment_value", "sum"),
            )
        )
        payment_by_order["payment_total_brl"] = payment_by_order["payment_total_brl"].round(2)
    else:
        payment_by_order = pd.DataFrame(columns=["order_id", "payment_count", "payment_total_brl"])
    payment_by_order["batch_id"] = eff_batch_id

    # Pre-aggregate order_reviews to order grain
    if len(reviews) > 0:
        reviews_num = reviews.copy()
        reviews_num["review_score"] = pd.to_numeric(reviews_num["review_score"], errors="coerce")
        review_by_order = (
            reviews_num.groupby("order_id", as_index=False)
            .agg(
                review_count=("review_id", "count"),
                avg_review_score=("review_score", "mean"),
            )
        )
    else:
        review_by_order = pd.DataFrame(columns=["order_id", "review_count", "avg_review_score"])
    review_by_order["batch_id"] = eff_batch_id

    # Build dw.fact_order (strictly 1 row per order_id; NEVER join geolocation)
    fact = (
        orders[
            [
                "order_id",
                "customer_id",
                "order_status",
                "order_purchase_timestamp",
                "order_estimated_delivery_date",
                "order_delivered_customer_date",
            ]
        ]
        .merge(dim_customer[["customer_id", "customer_state"]], on="customer_id", how="left")
        .merge(
            item_by_order[
                [
                    "order_id",
                    "item_count",
                    "seller_count",
                    "goods_brl",
                    "freight_brl",
                    "primary_category",
                    "primary_seller_state",
                ]
            ],
            on="order_id",
            how="left",
        )
        .merge(
            payment_by_order[["order_id", "payment_total_brl"]],
            on="order_id",
            how="left",
        )
        .merge(
            review_by_order[["order_id", "review_count"]],
            on="order_id",
            how="left",
        )
    )

    fact["batch_id"] = eff_batch_id
    fact["purchase_month_str"] = fact["order_purchase_timestamp"].dt.strftime("%Y-%m")
    fact["customer_state"] = _normalize_str_series(fact["customer_state"])
    fact["primary_seller_state"] = _normalize_str_series(fact["primary_seller_state"])
    fact["primary_category"] = _normalize_str_series(fact["primary_category"])
    fact["has_items"] = fact["item_count"].notna() & (fact["item_count"] > 0)
    fact["item_count"] = fact["item_count"].fillna(0).astype(int)
    fact["seller_count"] = fact["seller_count"].fillna(0).astype(int)
    fact["goods_brl"] = fact["goods_brl"].fillna(0.0).round(2)
    fact["freight_brl"] = fact["freight_brl"].fillna(0.0).round(2)
    fact["payment_total_brl"] = fact["payment_total_brl"].fillna(0.0).round(2)
    fact["review_count"] = fact["review_count"].fillna(0).astype(int)

    # promised_days: natural days between estimated date and purchase date
    est_date_only = fact["order_estimated_delivery_date"].dt.normalize()
    pur_date_only = fact["order_purchase_timestamp"].dt.normalize()
    diff_days = (est_date_only - pur_date_only).dt.days
    fact["promised_days"] = diff_days.where(diff_days.notna() & (diff_days >= 0), pd.NA)

    # Reconciliation checks BEFORE building views
    raw_order_count = len(orders)
    fact_order_count = len(fact)
    if raw_order_count != fact_order_count or fact["order_id"].duplicated().any():
        raise IngestionError(
            f"Fact order grain mismatch: raw={raw_order_count}, fact={fact_order_count}"
        )

    raw_goods_cents = _to_cents(items_num["price"])
    fact_goods_cents = _to_cents(fact["goods_brl"])
    if raw_goods_cents != fact_goods_cents:
        raise IngestionError(
            f"Goods reconciliation mismatch (cents): raw={raw_goods_cents}, fact={fact_goods_cents}"
        )

    raw_pay_cents = _to_cents(payments_num["payment_value"])
    fact_pay_cents = _to_cents(fact["payment_total_brl"])
    if raw_pay_cents != fact_pay_cents:
        raise IngestionError(
            f"Payment reconciliation mismatch (cents): raw={raw_pay_cents}, fact={fact_pay_cents}"
        )

    # ML views
    from commerce_copilot.risk.features import build_delay_labels, extract_purchase_features

    ml_features = extract_purchase_features(fact)
    ml_labels = build_delay_labels(fact, as_of=eff_as_of)

    # Semantic views (month x state, month x category)
    fact_with_label = fact.merge(
        ml_labels[["order_id", "label", "exclusion_reason"]],
        on="order_id",
        how="left",
    )
    fact_with_label["is_delivered_evaluable"] = fact_with_label["label"].notna().astype(int)
    fact_with_label["is_late"] = (fact_with_label["label"] == 1).fillna(False).astype(int)

    sem_monthly_state = (
        fact_with_label.groupby(["purchase_month_str", "customer_state"], as_index=False)
        .agg(
            order_count=("order_id", "count"),
            delivered_count=("is_delivered_evaluable", "sum"),
            late_count=("is_late", "sum"),
            gmv_brl=("goods_brl", "sum"),
        )
        .rename(columns={"purchase_month_str": "month", "customer_state": "state"})
        .sort_values(["month", "state"])
        .reset_index(drop=True)
    )
    sem_monthly_state["gmv_brl"] = sem_monthly_state["gmv_brl"].round(2)

    sem_monthly_category = (
        fact_with_label.groupby(["purchase_month_str", "primary_category"], as_index=False)
        .agg(
            order_count=("order_id", "count"),
            delivered_count=("is_delivered_evaluable", "sum"),
            late_count=("is_late", "sum"),
            gmv_brl=("goods_brl", "sum"),
        )
        .rename(columns={"purchase_month_str": "month", "primary_category": "category"})
        .sort_values(["month", "category"])
        .reset_index(drop=True)
    )
    sem_monthly_category["gmv_brl"] = sem_monthly_category["gmv_brl"].round(2)

    # Cross-view monthly reconciliation check
    st_m = (
        sem_monthly_state.groupby("month", as_index=False)[
            ["order_count", "delivered_count", "late_count", "gmv_brl"]
        ]
        .sum()
        .sort_values("month")
        .reset_index(drop=True)
    )
    cat_m = (
        sem_monthly_category.groupby("month", as_index=False)[
            ["order_count", "delivered_count", "late_count", "gmv_brl"]
        ]
        .sum()
        .sort_values("month")
        .reset_index(drop=True)
    )
    st_m["gmv_brl"] = st_m["gmv_brl"].round(2)
    cat_m["gmv_brl"] = cat_m["gmv_brl"].round(2)
    if not st_m.equals(cat_m):
        raise IngestionError("Semantic view monthly totals disagree between state and category views.")

    # Geolocation duplicate diagnostic (quality check only; never joined to fact)
    geo_dup_zips = int(geolocation["geolocation_zip_code_prefix"].duplicated().sum())
    missing_item_orders = int((~fact["has_items"]).sum())

    table_counts = {k: int(len(raw_tables[k])) for k in OLIST_CSV_MAP}
    reconciliation = {
        "check_status": "passed",
        "raw_orders": raw_order_count,
        "fact_orders": fact_order_count,
        "raw_goods_brl": float(Decimal(raw_goods_cents) / Decimal(100)),
        "fact_goods_brl": float(Decimal(fact_goods_cents) / Decimal(100)),
        "raw_payments_brl": float(Decimal(raw_pay_cents) / Decimal(100)),
        "fact_payments_brl": float(Decimal(fact_pay_cents) / Decimal(100)),
        "missing_item_orders": missing_item_orders,
        "geolocation_duplicate_zip_rows": geo_dup_zips,
        "semantic_views_reconciled": True,
        "total_raw_rows": sum(table_counts.values()),
    }

    return WarehouseSnapshot(
        batch_id=eff_batch_id,
        source=source,
        source_hash=source_hash,
        as_of=eff_as_of,
        table_counts=table_counts,
        reconciliation=reconciliation,
        dim_customer=dim_customer,
        dim_seller=dim_seller,
        dim_product=dim_product,
        item_by_order=item_by_order,
        payment_by_order=payment_by_order,
        review_by_order=review_by_order,
        fact_order=fact,
        ml_features=ml_features,
        ml_labels=ml_labels,
        sem_monthly_state=sem_monthly_state,
        sem_monthly_category=sem_monthly_category,
    )


def _copy_df_to_table(cur: Any, schema_table: str, df: pd.DataFrame, columns: list[str]) -> None:
    buf = io.StringIO()
    out = df[columns].copy()
    out.to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    col_sql = ", ".join(columns)
    cur.copy_expert(
        f"COPY {schema_table} ({col_sql}) FROM STDIN WITH (FORMAT csv, NULL '\\N')",
        buf,
    )


def ingest_to_postgres(
    database_url: str,
    raw_tables: dict[str, pd.DataFrame] | None = None,
    source: str = "demo",
    seed: int = DEMO_SEED,
    batch_id: str | None = None,
    sql_dir: Path | None = None,
) -> WarehouseSnapshot:
    """Idempotently load 9 raw tables, build star/semantic layers, grant roles, and verify checks in PG 18."""
    import psycopg2

    tables = raw_tables if raw_tables is not None else generate_demo_tables(seed=seed)
    snapshot = build_warehouse_tables(tables, batch_id=batch_id, source=source)

    cfg = parse_db_url(database_url)
    eff_sql_dir = sql_dir or SQL_DIR

    conn = psycopg2.connect(**cfg.to_psycopg2_kwargs())
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            for sql_file in ("01_raw.sql", "02_star.sql", "03_semantic.sql", "04_grants.sql"):
                sql_text = (eff_sql_dir / sql_file).read_text(encoding="utf-8")
                cur.execute(sql_text)

            # Idempotent reload for the same batch_id
            cur.execute("DELETE FROM audit.batch WHERE batch_id = %s", (snapshot.batch_id,))
            cur.execute(
                """
                INSERT INTO audit.batch
                    (batch_id, source, source_hash, table_counts, as_of, check_status, published)
                VALUES (%s, %s, %s, %s::jsonb, %s, 'pending', FALSE)
                """,
                (
                    snapshot.batch_id,
                    snapshot.source,
                    snapshot.source_hash,
                    json.dumps(snapshot.table_counts),
                    snapshot.as_of,
                ),
            )

            # Load raw 9 tables with batch_id & source_row_num
            for table_key, cols in RAW_TABLE_COLUMNS.items():
                df = tables[table_key].copy()
                df.insert(0, "source_row_num", range(1, len(df) + 1))
                df.insert(0, "batch_id", snapshot.batch_id)
                _copy_df_to_table(cur, f"raw.{table_key}", df, ["batch_id", "source_row_num", *cols])

            # Load dw tables from verified snapshot
            _copy_df_to_table(
                cur,
                "dw.dim_customer",
                snapshot.dim_customer,
                [
                    "batch_id",
                    "customer_id",
                    "customer_unique_id",
                    "customer_zip_code_prefix",
                    "customer_city",
                    "customer_state",
                ],
            )
            _copy_df_to_table(
                cur,
                "dw.dim_seller",
                snapshot.dim_seller,
                [
                    "batch_id",
                    "seller_id",
                    "seller_zip_code_prefix",
                    "seller_city",
                    "seller_state",
                ],
            )
            _copy_df_to_table(
                cur,
                "dw.dim_product",
                snapshot.dim_product,
                ["batch_id", "product_id", "raw_category_name", "category"],
            )
            if len(snapshot.item_by_order) > 0:
                _copy_df_to_table(
                    cur,
                    "dw.item_by_order",
                    snapshot.item_by_order,
                    [
                        "batch_id",
                        "order_id",
                        "item_count",
                        "seller_count",
                        "goods_brl",
                        "freight_brl",
                        "primary_category",
                        "primary_seller_id",
                        "primary_seller_state",
                    ],
                )
            if len(snapshot.payment_by_order) > 0:
                _copy_df_to_table(
                    cur,
                    "dw.payment_by_order",
                    snapshot.payment_by_order,
                    ["batch_id", "order_id", "payment_count", "payment_total_brl"],
                )
            if len(snapshot.review_by_order) > 0:
                _copy_df_to_table(
                    cur,
                    "dw.review_by_order",
                    snapshot.review_by_order,
                    ["batch_id", "order_id", "review_count", "avg_review_score"],
                )

            fact_out = snapshot.fact_order.copy()
            fact_out["promised_days"] = fact_out["promised_days"].astype("Int64")
            _copy_df_to_table(
                cur,
                "dw.fact_order",
                fact_out,
                [
                    "batch_id",
                    "order_id",
                    "customer_id",
                    "order_status",
                    "order_purchase_timestamp",
                    "purchase_month_str",
                    "order_estimated_delivery_date",
                    "order_delivered_customer_date",
                    "customer_state",
                    "primary_seller_state",
                    "primary_category",
                    "item_count",
                    "seller_count",
                    "goods_brl",
                    "freight_brl",
                    "promised_days",
                    "has_items",
                    "payment_total_brl",
                    "review_count",
                ],
            )

            # Mark published tentatively within transaction so semantic views resolve this batch for checks
            cur.execute("UPDATE audit.batch SET published = FALSE")
            cur.execute(
                """
                UPDATE audit.batch
                SET check_status = 'passed', published = TRUE, updated_at = NOW()
                WHERE batch_id = %s
                """,
                (snapshot.batch_id,),
            )

            # Run 05_checks.sql; any exception rolls back the entire transaction!
            cur.execute("SELECT set_config('copilot.batch_id', %s, true)", (snapshot.batch_id,))
            checks_sql = (eff_sql_dir / "05_checks.sql").read_text(encoding="utf-8")
            cur.execute(checks_sql)

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return snapshot
