"""Exhaustive regression tests for all 12 sqlglot 30.x AST guard rules and read-only executor."""

from __future__ import annotations

from typing import Any

import pytest

from commerce_copilot.data.repository import SnapshotRepository
from commerce_copilot.semantic.catalog import MetricCatalog, QueryIntentSpec
from commerce_copilot.semantic.compiler import compile_intent
from commerce_copilot.semantic.executor import QueryTimeoutError, SafeQueryExecutor
from commerce_copilot.semantic.guard import (
    SqlGuardError,
    inspect_raw_sql,
    validate_and_seal_query,
)


def _valid_intent() -> QueryIntentSpec:
    return QueryIntentSpec(
        metric="delay_rate",
        dimension="state",
        start_month="2026-01",
        end_month="2026-03",
        filter_value=None,
        sort="value_desc",
        limit=10,
    )


def test_valid_canonical_query_passes_all_12_rules_and_executes() -> None:
    catalog = MetricCatalog.load()
    repo = SnapshotRepository.from_demo(orders_per_month=60)
    intent = _valid_intent()
    compiled = compile_intent(intent, catalog)
    validated = validate_and_seal_query(compiled.sql, intent, catalog)

    assert validated.view_name == "sem.v_monthly_state"
    assert validated.params == ("2026-01", "2026-03")

    executor = SafeQueryExecutor(repository=repo, catalog=catalog)
    res = executor.execute(validated)
    assert len(res.rows) <= 10
    assert executor.audit_log[-1].decision == "allow"


@pytest.mark.parametrize(
    ("bad_sql", "expected_rule"),
    [
        # Rule 1: empty, too long, comments, semicolons, multi-statement, non-SELECT
        ("", 1),
        ("SELECT month FROM sem.v_monthly_state " + (" " * 4100), 1),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10 -- comment", 1),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10 /* c */", 1),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10; DROP TABLE raw.orders", 1),
        ("DELETE FROM sem.v_monthly_state", 1),
        ("DROP TABLE raw.orders", 1),
        ("SET statement_timeout = '0'", 1),
        # Rule 2 / 5: SELECT INTO, FOR UPDATE lock, CTE, JOIN, Subquery, UNION, Window, DISTINCT, HAVING, OFFSET
        ("SELECT month, SUM(gmv_brl) AS gmv_brl INTO tmp_tbl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 2),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10 FOR UPDATE", 2),
        ("WITH x AS (SELECT month FROM sem.v_monthly_state) SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 5),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state JOIN sem.v_monthly_category ON 1=1 WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 5),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM (SELECT * FROM sem.v_monthly_state) s WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 5),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month UNION SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month", 1),
        ("SELECT DISTINCT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 5),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month HAVING SUM(gmv_brl) > 0 ORDER BY month ASC LIMIT 10", 5),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10 OFFSET 5", 5),
        # Rule 3 & 4: Unauthorized schemas/tables, aliases, quoted identifiers, wildcards
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM raw.orders WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 4),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM pg_catalog.pg_tables WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 4),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM information_schema.columns WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 4),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM ml.v_delay_label WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 4),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state AS s WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 4),
        ('SELECT "month", SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY "month" ORDER BY "month" ASC LIMIT 10', 4),
        ("SELECT * FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 4),
        # Rule 6, 7, 8: Cross-view column mixing, alias shadowing, extra functions, casts, arithmetic
        ("SELECT month, category, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month, category ORDER BY month ASC LIMIT 10", 6),
        ("SELECT month, SUM(gmv_brl) AS fake_alias FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 8),
        ("SELECT month, AVG(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 8),
        ("SELECT month, CAST(SUM(gmv_brl) AS TEXT) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 8),
        # Rule 9: OR filter, unparameterized literal
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s OR month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 9),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= '2026-01' AND month < '2026-02' GROUP BY month ORDER BY month ASC LIMIT 10", 9),
        # Rule 10: GROUP BY mismatch, positional ORDER BY
        ("SELECT month, state, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 10", 10),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY 1 LIMIT 10", 10),
        # Rule 11: LIMIT 0, negative, ALL, placeholder
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT 0", 11),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT -5", 11),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT ALL", 11),
        ("SELECT month, SUM(gmv_brl) AS gmv_brl FROM sem.v_monthly_state WHERE month >= %s AND month < %s GROUP BY month ORDER BY month ASC LIMIT %s", 11),
    ],
)
def test_guard_rejects_all_forbidden_sql_patterns(bad_sql: str, expected_rule: int) -> None:
    dec = inspect_raw_sql(bad_sql)
    assert not dec.allowed
    assert dec.rule_number == expected_rule


def test_rule_11_limit_clamping_and_injection() -> None:
    catalog = MetricCatalog.load()
    intent = QueryIntentSpec(
        metric="gmv_brl",
        dimension="state",
        start_month="2026-01",
        end_month="2026-02",
        sort="month_asc",
        limit=200,
    )
    # Missing LIMIT -> injected 200
    sql_no_limit = (
        "SELECT month, state, SUM(gmv_brl) AS gmv_brl "
        "FROM sem.v_monthly_state WHERE month >= %s AND month < %s "
        "GROUP BY month, state ORDER BY month ASC, state ASC"
    )
    val1 = validate_and_seal_query(sql_no_limit, intent, catalog)
    assert val1.limit_clamped is True
    assert "LIMIT 200" in val1.sql

    # LIMIT 999 -> clamped to 200
    sql_over_limit = sql_no_limit + " LIMIT 999"
    val2 = validate_and_seal_query(sql_over_limit, intent, catalog)
    assert val2.limit_clamped is True
    assert "LIMIT 200" in val2.sql


def test_rule_12_canonical_ast_mismatch_and_raw_string_execution_blocked() -> None:
    catalog = MetricCatalog.load()
    repo = SnapshotRepository.from_demo(orders_per_month=40)
    intent_a = QueryIntentSpec(
        metric="gmv_brl",
        dimension="state",
        start_month="2026-01",
        end_month="2026-02",
        sort="month_asc",
        limit=10,
    )
    intent_b = QueryIntentSpec(
        metric="order_count",
        dimension="state",
        start_month="2026-01",
        end_month="2026-02",
        sort="month_asc",
        limit=10,
    )
    compiled_a = compile_intent(intent_a, catalog)
    with pytest.raises(SqlGuardError) as exc_info:
        validate_and_seal_query(compiled_a.sql, intent_b, catalog)
    assert exc_info.value.rule_number == 12

    # Executor rejects raw SQL strings
    executor = SafeQueryExecutor(repository=repo, catalog=catalog)
    with pytest.raises(PermissionError):
        executor.execute("SELECT 1")  # type: ignore[arg-type]


def test_postgres_transaction_readonly_isolation_and_timeout_rollback() -> None:
    """Verify READ ONLY, pg_catalog search_path, 2000ms timeout, rollback & RESET ALL."""
    catalog = MetricCatalog.load()
    repo = SnapshotRepository.from_demo(orders_per_month=40)
    intent = _valid_intent()
    compiled = compile_intent(intent, catalog)
    validated = validate_and_seal_query(compiled.sql, intent, catalog)

    executed_stmts: list[str] = []
    rolled_back = {"count": 0}

    class FakeCursor:
        def __init__(self, fail_timeout: bool = False) -> None:
            self.fail_timeout = fail_timeout

        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            executed_stmts.append(sql)
            if self.fail_timeout and sql.startswith("SELECT"):
                err = RuntimeError("canceling statement due to statement timeout")
                err.pgcode = "57014"  # type: ignore[attr-defined]
                raise err

        def fetchmany(self, size: int) -> list[tuple[Any, ...]]:
            return [("2026-01", "SP", 0.08)]

    class FakeConn:
        def __init__(self, fail_timeout: bool = False) -> None:
            self.autocommit = True
            self.fail_timeout = fail_timeout

        def cursor(self) -> FakeCursor:
            return FakeCursor(fail_timeout=self.fail_timeout)

        def rollback(self) -> None:
            rolled_back["count"] += 1

    executor = SafeQueryExecutor(repository=repo, catalog=catalog, statement_timeout_ms=2000)
    res = executor.execute(validated, pg_connection=FakeConn(fail_timeout=False))
    assert len(res.rows) == 1
    assert executed_stmts[0] == "SET TRANSACTION READ ONLY"
    assert executed_stmts[1] == "SET LOCAL search_path = pg_catalog"
    assert executed_stmts[2] == "SET LOCAL statement_timeout = '2000ms'"
    assert executed_stmts[-1] == "RESET ALL"
    assert rolled_back["count"] >= 1

    # Timeout triggers rollback and maps to QueryTimeoutError (HTTP 504)
    with pytest.raises(QueryTimeoutError):
        executor.execute(validated, pg_connection=FakeConn(fail_timeout=True))
    assert executor.audit_log[-1].reason_code == "QUERY_TIMEOUT"
