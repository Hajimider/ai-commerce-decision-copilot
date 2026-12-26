"""Semantic metric catalog, structured SQL compiler, 12-rule sqlglot AST guard, and safe executor."""

from commerce_copilot.semantic.catalog import MetricCatalog, MetricSpec, QueryIntentSpec
from commerce_copilot.semantic.compiler import CompiledQuery, compile_intent
from commerce_copilot.semantic.executor import (
    AuditRecord,
    QueryExecutionResult,
    QueryRow,
    QueryTimeoutError,
    SafeQueryExecutor,
)
from commerce_copilot.semantic.guard import (
    POLICY_VERSION,
    GuardDecision,
    SqlGuardError,
    ValidatedQuery,
    inspect_raw_sql,
    validate_and_seal_query,
)

__all__ = [
    "AuditRecord",
    "CompiledQuery",
    "GuardDecision",
    "MetricCatalog",
    "MetricSpec",
    "POLICY_VERSION",
    "QueryExecutionResult",
    "QueryIntentSpec",
    "QueryRow",
    "QueryTimeoutError",
    "SafeQueryExecutor",
    "SqlGuardError",
    "ValidatedQuery",
    "compile_intent",
    "inspect_raw_sql",
    "validate_and_seal_query",
]
