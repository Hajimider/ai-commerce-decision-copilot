"""Snapshot-scoped data repository for ML training, attribution, and semantic queries.

Never executes free-form LLM text; uses only fixed parameterized queries or frozen snapshots.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from commerce_copilot.config import parse_db_url
from commerce_copilot.data.demo import DEMO_SEED, generate_demo_tables
from commerce_copilot.data.ingest import WarehouseSnapshot, build_warehouse_tables


class DataRepository(ABC):
    """Abstract read interface over a single reconciled snapshot."""

    @abstractmethod
    def get_snapshot_meta(self) -> dict[str, Any]:
        """Return snapshot_id, source, as_of, table_counts, reconciliation."""

    @abstractmethod
    def get_monthly_state(self) -> pd.DataFrame:
        """Return sem.v_monthly_state rows."""

    @abstractmethod
    def get_monthly_category(self) -> pd.DataFrame:
        """Return sem.v_monthly_category rows."""

    @abstractmethod
    def get_training_frame(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (ml.v_purchase_features, ml.v_delay_label) for the active snapshot."""

    def get_available_months(self) -> list[str]:
        df = self.get_monthly_state()
        if df.empty:
            return []
        return sorted(df["month"].astype(str).unique().tolist())

    def get_complete_months(self) -> set[str]:
        meta = self.get_snapshot_meta()
        incomplete = set(meta.get("incomplete_months", []))
        return set(self.get_available_months()) - incomplete

    def get_attribution_rows(
        self,
        dimension: str,
        base_month: str,
        current_month: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return ALL group rows (never truncated to Top N) for base and current months."""
        if dimension == "state":
            df = self.get_monthly_state()
            key_col = "state"
        elif dimension == "category":
            df = self.get_monthly_category()
            key_col = "category"
        else:
            raise ValueError(f"Unsupported attribution dimension: {dimension!r}")

        base_df = (
            df[df["month"] == base_month]
            .rename(columns={key_col: "group_key"})
            .copy()
        )
        curr_df = (
            df[df["month"] == current_month]
            .rename(columns={key_col: "group_key"})
            .copy()
        )
        return base_df, curr_df


class SnapshotRepository(DataRepository):
    """In-memory or JSON-fixture-backed frozen snapshot repository (zero DB dependency)."""

    def __init__(
        self,
        snapshot: WarehouseSnapshot | None = None,
        *,
        snapshot_meta: dict[str, Any] | None = None,
        monthly_state: pd.DataFrame | None = None,
        monthly_category: pd.DataFrame | None = None,
        ml_features: pd.DataFrame | None = None,
        ml_labels: pd.DataFrame | None = None,
    ) -> None:
        if snapshot is not None:
            self._snapshot = snapshot
            self._meta = {
                "snapshot_id": snapshot.snapshot_id,
                "source": snapshot.source,
                "source_hash": snapshot.source_hash,
                "as_of": snapshot.as_of.isoformat(sep=" "),
                "table_counts": snapshot.table_counts,
                "reconciliation": snapshot.reconciliation,
                "incomplete_months": [],
            }
            self._monthly_state = snapshot.sem_monthly_state.copy()
            self._monthly_category = snapshot.sem_monthly_category.copy()
            self._ml_features = snapshot.ml_features.copy()
            self._ml_labels = snapshot.ml_labels.copy()
        else:
            if snapshot_meta is None or monthly_state is None or monthly_category is None:
                raise ValueError("Provide either snapshot or explicit snapshot_meta + semantic tables.")
            self._snapshot = None
            self._meta = dict(snapshot_meta)
            self._monthly_state = monthly_state.copy()
            self._monthly_category = monthly_category.copy()
            self._ml_features = ml_features.copy() if ml_features is not None else pd.DataFrame()
            self._ml_labels = ml_labels.copy() if ml_labels is not None else pd.DataFrame()

    @classmethod
    def from_demo(cls, seed: int = DEMO_SEED, orders_per_month: int = 200) -> SnapshotRepository:
        raw_tables = generate_demo_tables(seed=seed, orders_per_month=orders_per_month)
        snap = build_warehouse_tables(raw_tables, source="demo")
        return cls(snapshot=snap)

    @classmethod
    def from_fixture_file(cls, path: Path) -> SnapshotRepository:
        """Load a frozen eval fixture JSON file."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        st_cols = ["month", "state", "order_count", "delivered_count", "late_count", "gmv_brl"]
        cat_cols = ["month", "category", "order_count", "delivered_count", "late_count", "gmv_brl"]
        df_st = pd.DataFrame(payload.get("monthly_state", []), columns=st_cols)
        df_cat = pd.DataFrame(payload.get("monthly_category", []), columns=cat_cols)
        for df in (df_st, df_cat):
            if not df.empty:
                df["order_count"] = df["order_count"].astype(int)
                df["delivered_count"] = df["delivered_count"].astype(int)
                df["late_count"] = df["late_count"].astype(int)
                df["gmv_brl"] = df["gmv_brl"].apply(lambda v: float(Decimal(str(v))))
        meta = {
            "snapshot_id": payload["snapshot_id"],
            "source": payload.get("source", "eval_fixture"),
            "as_of": payload.get("as_of", "2026-05-31 23:59:59"),
            "incomplete_months": payload.get("incomplete_months", []),
            "table_counts": {},
            "reconciliation": {"check_status": "passed", "semantic_views_reconciled": True},
        }
        return cls(snapshot_meta=meta, monthly_state=df_st, monthly_category=df_cat)

    @property
    def warehouse_snapshot(self) -> WarehouseSnapshot | None:
        return self._snapshot

    def get_snapshot_meta(self) -> dict[str, Any]:
        return dict(self._meta)

    def get_monthly_state(self) -> pd.DataFrame:
        return self._monthly_state.copy()

    def get_monthly_category(self) -> pd.DataFrame:
        return self._monthly_category.copy()

    def get_training_frame(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self._ml_features.copy(), self._ml_labels.copy()


class PostgresRepository(DataRepository):
    """Role-isolated PostgreSQL 18 repository using fixed parameterized statements only."""

    def __init__(
        self,
        database_url: str,
        train_url: str | None = None,
        attribution_url: str | None = None,
    ) -> None:
        self._cfg = parse_db_url(database_url)
        self._train_cfg = parse_db_url(train_url or database_url)
        self._attr_cfg = parse_db_url(attribution_url or database_url)

    def _query_df(self, cfg_obj: Any, sql: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
        import psycopg2

        conn = psycopg2.connect(**cfg_obj.to_psycopg2_kwargs())
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute("SET LOCAL search_path = pg_catalog")
                cur.execute("SET LOCAL statement_timeout = '5000ms'")
                cur.execute(sql, params)
                cols = [d[0] for d in cur.description] if cur.description else []
                rows = cur.fetchall() if cur.description else []
            conn.rollback()
            return pd.DataFrame(rows, columns=cols)
        finally:
            conn.close()

    def get_snapshot_meta(self) -> dict[str, Any]:
        df = self._query_df(
            self._cfg,
            """
            SELECT batch_id, source, source_hash, table_counts, as_of, check_status
            FROM audit.batch
            WHERE check_status = 'passed' AND published = TRUE
            ORDER BY updated_at DESC, created_at DESC
            LIMIT 1
            """,
        )
        if df.empty:
            raise RuntimeError("No published accepted batch found in PostgreSQL audit.batch.")
        row = df.iloc[0]
        as_of_val = row["as_of"]
        return {
            "snapshot_id": str(row["batch_id"]),
            "source": str(row["source"]),
            "source_hash": str(row["source_hash"]),
            "as_of": as_of_val.isoformat(sep=" ") if isinstance(as_of_val, datetime) else str(as_of_val),
            "table_counts": dict(row["table_counts"]) if row["table_counts"] else {},
            "reconciliation": {"check_status": str(row["check_status"])},
            "incomplete_months": [],
        }

    def get_monthly_state(self) -> pd.DataFrame:
        df = self._query_df(
            self._attr_cfg,
            """
            SELECT month, state, order_count, delivered_count, late_count, gmv_brl
            FROM sem.v_monthly_state
            ORDER BY month ASC, state ASC
            """,
        )
        if not df.empty:
            df["order_count"] = df["order_count"].astype(int)
            df["delivered_count"] = df["delivered_count"].astype(int)
            df["late_count"] = df["late_count"].astype(int)
            df["gmv_brl"] = df["gmv_brl"].astype(float)
        return df

    def get_monthly_category(self) -> pd.DataFrame:
        df = self._query_df(
            self._attr_cfg,
            """
            SELECT month, category, order_count, delivered_count, late_count, gmv_brl
            FROM sem.v_monthly_category
            ORDER BY month ASC, category ASC
            """,
        )
        if not df.empty:
            df["order_count"] = df["order_count"].astype(int)
            df["delivered_count"] = df["delivered_count"].astype(int)
            df["late_count"] = df["late_count"].astype(int)
            df["gmv_brl"] = df["gmv_brl"].astype(float)
        return df

    def get_training_frame(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        meta = self.get_snapshot_meta()
        batch_id = meta["snapshot_id"]
        feat_df = self._query_df(
            self._train_cfg,
            """
            SELECT batch_id, order_id, order_purchase_timestamp,
                   purchase_month, purchase_weekday, purchase_hour,
                   customer_state, primary_seller_state, primary_category,
                   item_count, seller_count, goods_brl, freight_brl, promised_days
            FROM ml.v_purchase_features
            WHERE batch_id = %s
            ORDER BY order_purchase_timestamp ASC, order_id ASC
            """,
            (batch_id,),
        )
        label_df = self._query_df(
            self._train_cfg,
            """
            SELECT batch_id, order_id, label, observed_at, exclusion_reason
            FROM ml.v_delay_label
            WHERE batch_id = %s
            ORDER BY order_id ASC
            """,
            (batch_id,),
        )
        return feat_df, label_df
