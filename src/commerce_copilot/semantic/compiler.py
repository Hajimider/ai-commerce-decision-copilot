"""Deterministic structured intent to canonical PostgreSQL SELECT compiler."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import exp

from commerce_copilot.semantic.catalog import MetricCatalog, QueryIntentSpec


@dataclass(frozen=True)
class CompiledQuery:
    """Server-compiled canonical query before AST sealing."""

    intent: QueryIntentSpec
    view_name: str
    sql: str
    params: tuple[Any, ...]
    ast: exp.Select
    columns: tuple[str, ...]
    intent_hash: str
    query_hash: str


def compile_intent(intent: QueryIntentSpec, catalog: MetricCatalog) -> CompiledQuery:
    """Compile a validated QueryIntentSpec into canonical parameterized PostgreSQL SQL."""
    valid_intent = catalog.validate_intent(intent)
    view_name = catalog.resolve_view(valid_intent.metric, valid_intent.dimension)

    dim = valid_intent.dimension
    metric = valid_intent.metric

    # Projections
    select_parts: list[str] = ["month"]
    columns: list[str] = ["month"]
    if dim is not None:
        select_parts.append(dim)
        columns.append(dim)

    if metric == "delay_rate":
        select_parts.append("SUM(late_count) / NULLIF(SUM(delivered_count), 0) AS delay_rate")
    else:
        select_parts.append(f"SUM({metric}) AS {metric}")
    columns.append(metric)

    # Parameterized WHERE (AND conjunction only)
    where_parts: list[str] = ["month >= %s", "month < %s"]
    params: list[Any] = [valid_intent.start_month, valid_intent.end_month]
    if dim is not None and valid_intent.filter_value is not None:
        where_parts.append(f"{dim} = %s")
        params.append(valid_intent.filter_value)

    # GROUP BY strictly matches non-aggregated projected dimensions
    group_parts = ["month"] + ([dim] if dim is not None else [])

    # Stable ORDER BY
    if valid_intent.sort == "month_asc":
        order_parts = ["month ASC"] + ([f"{dim} ASC"] if dim is not None else [])
    else:
        order_parts = [f"{metric} DESC", "month ASC"] + ([f"{dim} ASC"] if dim is not None else [])

    raw_sql = (
        f"SELECT {', '.join(select_parts)} "
        f"FROM {view_name} "
        f"WHERE {' AND '.join(where_parts)} "
        f"GROUP BY {', '.join(group_parts)} "
        f"ORDER BY {', '.join(order_parts)} "
        f"LIMIT {int(valid_intent.limit)}"
    )

    parsed = sqlglot.parse_one(raw_sql, read="postgres")
    if not isinstance(parsed, exp.Select):
        raise RuntimeError("Compiler produced non-Select AST.")
    canonical_sql = parsed.sql(dialect="postgres")
    canonical_ast = sqlglot.parse_one(canonical_sql, read="postgres")
    if not isinstance(canonical_ast, exp.Select):
        raise RuntimeError("Canonical re-parse produced non-Select AST.")

    query_hash = hashlib.sha256(canonical_sql.encode("utf-8")).hexdigest()[:16]
    return CompiledQuery(
        intent=valid_intent,
        view_name=view_name,
        sql=canonical_sql,
        params=tuple(params),
        ast=canonical_ast,
        columns=tuple(columns),
        intent_hash=valid_intent.intent_hash(),
        query_hash=query_hash,
    )
