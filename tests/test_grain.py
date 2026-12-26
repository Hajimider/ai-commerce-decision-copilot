"""Regression tests for 9-table grain integrity, non-fanout joins, and cross-layer reconciliation."""

from __future__ import annotations

import pandas as pd
import pytest

from commerce_copilot.data.demo import DEMO_SEED, generate_demo_tables
from commerce_copilot.data.ingest import (
    OLIST_CSV_MAP,
    IngestionError,
    build_warehouse_tables,
)


def test_demo_nine_tables_and_edge_cases() -> None:
    tables = generate_demo_tables(seed=DEMO_SEED, orders_per_month=120)
    assert set(tables.keys()) == set(OLIST_CSV_MAP.keys())

    # Multi-item, multi-payment, multi-review, duplicate geolocation zip prefixes
    assert (tables["order_items"].groupby("order_id").size() > 1).any()
    assert (tables["order_payments"].groupby("order_id").size() > 1).any()
    assert (tables["order_reviews"].groupby("order_id").size() > 1).any()
    assert tables["geolocation"]["geolocation_zip_code_prefix"].duplicated().any()

    # Cross-month delivery, late & undelivered/canceled orders
    orders = tables["orders"].copy()
    pur_m = pd.to_datetime(orders["order_purchase_timestamp"]).dt.strftime("%Y-%m")
    del_m = pd.to_datetime(orders["order_delivered_customer_date"], errors="coerce").dt.strftime("%Y-%m")
    assert (pur_m != del_m).any()
    assert (orders["order_status"] == "canceled").any()
    assert (orders["order_status"] == "shipped").any()
    assert len(pur_m.unique()) >= 14


def test_idempotent_build_and_reconciliation() -> None:
    tables = generate_demo_tables(seed=DEMO_SEED, orders_per_month=120)
    snap1 = build_warehouse_tables(tables, source="demo")
    snap2 = build_warehouse_tables(tables, source="demo")

    assert snap1.batch_id == snap2.batch_id
    assert snap1.source_hash == snap2.source_hash
    assert snap1.reconciliation["check_status"] == "passed"
    assert snap1.reconciliation["raw_orders"] == snap1.reconciliation["fact_orders"]
    assert snap1.reconciliation["raw_goods_brl"] == snap1.reconciliation["fact_goods_brl"]
    assert snap1.reconciliation["raw_payments_brl"] == snap1.reconciliation["fact_payments_brl"]
    assert snap1.reconciliation["geolocation_duplicate_zip_rows"] > 0
    assert snap1.reconciliation["missing_item_orders"] > 0

    # No fanout: fact_order has exact 1 row per order_id
    assert len(snap1.fact_order) == len(tables["orders"])
    assert not snap1.fact_order["order_id"].duplicated().any()

    # Semantic views agree identically on every month
    st_m = (
        snap1.sem_monthly_state.groupby("month")[
            ["order_count", "delivered_count", "late_count", "gmv_brl"]
        ]
        .sum()
        .round(2)
    )
    cat_m = (
        snap1.sem_monthly_category.groupby("month")[
            ["order_count", "delivered_count", "late_count", "gmv_brl"]
        ]
        .sum()
        .round(2)
    )
    assert st_m.equals(cat_m)


def test_translation_conflict_blocks_ingestion() -> None:
    tables = generate_demo_tables(seed=DEMO_SEED, orders_per_month=60)
    conflict_row = pd.DataFrame(
        [
            {
                "product_category_name": "cama_mesa_banho",
                "product_category_name_english": "conflicting_english_name",
            }
        ]
    )
    tables["category_translation"] = pd.concat(
        [tables["category_translation"], conflict_row], ignore_index=True
    )
    with pytest.raises(IngestionError, match="Category translation conflict"):
        build_warehouse_tables(tables, source="demo")


def test_unknown_state_and_category_mapping() -> None:
    tables = generate_demo_tables(seed=DEMO_SEED, orders_per_month=80)
    snap = build_warehouse_tables(tables, source="demo")
    assert "UNKNOWN" in set(snap.dim_product["category"])
    assert "UNKNOWN" in set(snap.fact_order["primary_category"])
    assert not snap.fact_order["customer_state"].isna().any()
