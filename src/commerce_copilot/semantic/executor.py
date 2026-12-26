"""Least-privilege read-only query executor with PostgreSQL 18 transaction isolation & audit log."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pandas as pd

from commerce_copilot.config import parse_db_url
from commerce_copilot.data.repository import DataRepository
from commerce_copilot.semantic.catalog import MetricCatalog
from commerce_copilot.semantic.guard import MAX_LIMIT, POLICY_VERSION, ValidatedQuery


class QueryTimeoutError(TimeoutError):
    """Raised when a semantic query exceeds statement_timeout (mapped to HTTP 504)."""


@dataclass(frozen=True)
class AuditRecord:
    trace_id: str
    intent_hash: str
    query_hash: str
    policy_version: str
    decision: str
    reason_code: str
    row_count: int
    elapsed_ms: float


@dataclass(frozen=True)
class QueryRow:
    month: str
    dimension_value: str | None
    metric: str
    value: Decimal | None
    unit: str
    null_reason: str | None = None


@dataclass(frozen=True)
class QueryExecutionResult:
    columns: list[str]
    rows: list[QueryRow]
    limit: int
    audit: AuditRecord


class SafeQueryExecutor:
    """Executes ONLY guard-sealed ValidatedQuery tokens against PG 18 or frozen snapshot."""

    def __init__(
        self,
        repository: DataRepository,
        catalog: MetricCatalog,
        *,
        query_database_url: str | None = None,
        statement_timeout_ms: int = 2000,
    ) -> None:
        self._repo = repository
        self._catalog = catalog
        self._query_db_cfg = parse_db_url(query_database_url) if query_database_url else None
        self._timeout_ms = int(statement_timeout_ms)
        self.audit_log: list[AuditRecord] = []

    def record_audit(
        self,
        *,
        trace_id: str,
        intent_hash: str,
        query_hash: str,
        decision: str,
        reason_code: str,
        row_count: int = 0,
        elapsed_ms: float = 0.0,
    ) -> AuditRecord:
        rec = AuditRecord(
            trace_id=trace_id,
            intent_hash=intent_hash,
            query_hash=query_hash,
            policy_version=POLICY_VERSION,
            decision=decision,
            reason_code=reason_code,
            row_count=row_count,
            elapsed_ms=round(elapsed_ms, 2),
        )
        self.audit_log.append(rec)
        return rec

    def execute(
        self,
        validated: ValidatedQuery,
        *,
        trace_id: str | None = None,
        pg_connection: Any | None = None,
    ) -> QueryExecutionResult:
        """Execute a sealed ValidatedQuery. Raw SQL strings are unconditionally rejected."""
        if not isinstance(validated, ValidatedQuery) or not getattr(validated, "_sealed", False):
            raise PermissionError(
                "SafeQueryExecutor only accepts guard-sealed ValidatedQuery objects."
            )

        eff_trace_id = trace_id or uuid.uuid4().hex[:16]
        t0 = time.perf_counter()

        try:
            if pg_connection is not None or self._query_db_cfg is not None:
                raw_rows = self._execute_postgres(validated, conn=pg_connection)
            else:
                raw_rows = self._execute_snapshot(validated)
        except QueryTimeoutError:
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.record_audit(
                trace_id=eff_trace_id,
                intent_hash=validated.intent_hash,
                query_hash=validated.query_hash,
                decision="error",
                reason_code="QUERY_TIMEOUT",
                row_count=0,
                elapsed_ms=elapsed,
            )
            raise

        # Enforce hard 200-row ceiling
        capped_rows = raw_rows[: min(validated.intent.limit, MAX_LIMIT)]
        metric_spec = self._catalog.get_metric(validated.intent.metric)
        dim = validated.intent.dimension

        out_rows: list[QueryRow] = []
        for row_tuple in capped_rows:
            if dim is not None:
                m_val, d_val, val_raw = row_tuple
                dim_str = str(d_val) if d_val is not None else "UNKNOWN"
            else:
                m_val, val_raw = row_tuple
                dim_str = None

            if val_raw is None or (isinstance(val_raw, float) and pd.isna(val_raw)):
                dec_val = None
                null_reason = (
                    "ZERO_DENOMINATOR"
                    if validated.intent.metric == "delay_rate"
                    else "NO_DATA"
                )
            else:
                if metric_spec.unit == "BRL":
                    dec_val = Decimal(str(val_raw)).quantize(Decimal("0.01"))
                elif metric_spec.unit == "count":
                    dec_val = Decimal(int(round(float(val_raw))))
                else:
                    dec_val = Decimal(str(val_raw))
                null_reason = None

            out_rows.append(
                QueryRow(
                    month=str(m_val),
                    dimension_value=dim_str,
                    metric=validated.intent.metric,
                    value=dec_val,
                    unit=metric_spec.unit,
                    null_reason=null_reason,
                )
            )

        elapsed = (time.perf_counter() - t0) * 1000.0
        audit = self.record_audit(
            trace_id=eff_trace_id,
            intent_hash=validated.intent_hash,
            query_hash=validated.query_hash,
            decision="allow",
            reason_code="OK",
            row_count=len(out_rows),
            elapsed_ms=elapsed,
        )
        return QueryExecutionResult(
            columns=list(validated.columns),
            rows=out_rows,
            limit=validated.intent.limit,
            audit=audit,
        )

    def _execute_postgres(
        self,
        validated: ValidatedQuery,
        *,
        conn: Any | None = None,
    ) -> list[tuple[Any, ...]]:
        """Execute inside READ ONLY transaction with pg_catalog search_path & 2000ms timeout."""
        owned = conn is None
        if owned:
            import psycopg2

            assert self._query_db_cfg is not None
            conn = psycopg2.connect(**self._query_db_cfg.to_psycopg2_kwargs())

        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute("SET LOCAL search_path = pg_catalog")
                cur.execute(f"SET LOCAL statement_timeout = '{self._timeout_ms}ms'")
                cur.execute(validated.sql, validated.params)
                rows = cur.fetchmany(min(validated.intent.limit, MAX_LIMIT))
            conn.rollback()
            return list(rows)
        except Exception as exc:
            conn.rollback()
            msg = str(exc).lower()
            if "statement timeout" in msg or "canceling statement" in msg or getattr(exc, "pgcode", None) == "57014":
                raise QueryTimeoutError("Semantic query exceeded statement_timeout.") from exc
            raise
        finally:
            try:
                with conn.cursor() as reset_cur:
                    reset_cur.execute("RESET ALL")
                conn.rollback()
            except Exception:
                pass
            if owned:
                conn.close()

    def _execute_snapshot(self, validated: ValidatedQuery) -> list[tuple[Any, ...]]:
        """Execute canonical intent equivalently on the frozen snapshot DataFrame."""
        intent = validated.intent
        if validated.view_name == "sem.v_monthly_category":
            df = self._repo.get_monthly_category()
            dim_col = "category"
        else:
            df = self._repo.get_monthly_state()
            dim_col = "state"

        if df.empty:
            return []

        mask = (df["month"] >= intent.start_month) & (df["month"] < intent.end_month)
        if intent.dimension is not None and intent.filter_value is not None:
            mask = mask & (df[dim_col] == intent.filter_value)
        filtered = df.loc[mask].copy()
        if filtered.empty:
            return []

        group_cols = ["month"] + ([dim_col] if intent.dimension is not None else [])
        agg = filtered.groupby(group_cols, as_index=False).agg(
            order_count=("order_count", "sum"),
            delivered_count=("delivered_count", "sum"),
            late_count=("late_count", "sum"),
            gmv_brl=("gmv_brl", "sum"),
        )

        # Compute exact Decimal values to match PostgreSQL NUMERIC precision
        records: list[dict[str, Any]] = []
        for _, r in agg.iterrows():
            rec: dict[str, Any] = {"month": str(r["month"])}
            if intent.dimension is not None:
                rec[dim_col] = str(r[dim_col])

            if intent.metric == "delay_rate":
                dc = Decimal(int(r["delivered_count"]))
                lc = Decimal(int(r["late_count"]))
                rec["val"] = (lc / dc) if dc > 0 else None
            elif intent.metric == "gmv_brl":
                rec["val"] = Decimal(str(round(float(r["gmv_brl"]), 2))).quantize(Decimal("0.01"))
            else:
                rec["val"] = Decimal(int(r[intent.metric]))
            records.append(rec)

        if intent.sort == "month_asc":
            records.sort(
                key=lambda x: (x["month"], x.get(dim_col, ""))
            )
        else:
            # PostgreSQL DESC puts NULLS FIRST by default
            records.sort(
                key=lambda x: (
                    0 if x["val"] is None else 1,
                    Decimal("0") if x["val"] is None else -x["val"],
                    x["month"],
                    x.get(dim_col, ""),
                )
            )

        out: list[tuple[Any, ...]] = []
        for rec in records[: min(intent.limit, MAX_LIMIT)]:
            if intent.dimension is not None:
                out.append((rec["month"], rec[dim_col], rec["val"]))
            else:
                out.append((rec["month"], rec["val"]))
        return out
