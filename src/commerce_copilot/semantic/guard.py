"""12-rule sqlglot 30.x PostgreSQL AST sandbox guard and query sealer."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from commerce_copilot.semantic.catalog import MetricCatalog, QueryIntentSpec
from commerce_copilot.semantic.compiler import compile_intent

POLICY_VERSION = "1.0.0"
MAX_SQL_LENGTH = 4096
MAX_LIMIT = 200

ALLOWED_VIEWS: dict[str, frozenset[str]] = {
    "sem.v_monthly_state": frozenset(
        {"month", "state", "order_count", "delivered_count", "late_count", "gmv_brl"}
    ),
    "sem.v_monthly_category": frozenset(
        {"month", "category", "order_count", "delivered_count", "late_count", "gmv_brl"}
    ),
}

VIEW_DIMENSION: dict[str, str] = {
    "sem.v_monthly_state": "state",
    "sem.v_monthly_category": "category",
}

ALLOWED_SUM_METRICS: frozenset[str] = frozenset(
    {"order_count", "delivered_count", "late_count", "gmv_brl"}
)

FORBIDDEN_SCHEMA_TOKENS: frozenset[str] = frozenset(
    {"pg_catalog", "information_schema", "raw", "dw", "ml", "audit", "pg_toast", "pg_temp"}
)

# Exhaustive AST node allowlist for Rule 2 / 4 / 5 / 8
ALLOWED_NODE_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.From,
    exp.Table,
    exp.Column,
    exp.Identifier,
    exp.Alias,
    exp.Sum,
    exp.Div,
    exp.Nullif,
    exp.Literal,
    exp.Where,
    exp.And,
    exp.GTE,
    exp.LT,
    exp.EQ,
    exp.Placeholder,
    exp.Group,
    exp.Order,
    exp.Ordered,
    exp.Limit,
)

# Clauses on Select that MUST be empty / None (Rule 2 & 5)
FORBIDDEN_SELECT_ARGS: tuple[str, ...] = (
    "with_",
    "joins",
    "distinct",
    "having",
    "offset",
    "fetch",
    "windows",
    "qualify",
    "laterals",
    "into",
    "locks",
    "sample",
    "hint",
    "pivots",
    "prewhere",
    "cluster",
    "distribute",
    "sort",
    "options",
)

COMMENT_PATTERN = re.compile(r"(--|/\*|\*/)")


class SqlGuardError(PermissionError):
    """Raised when candidate SQL fails any of the 12 AST guard rules."""

    def __init__(self, reason_code: str, message: str, rule_number: int) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.rule_number = rule_number


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    reason_code: str
    rule_number: int
    message: str
    normalized_sql: str | None = None
    view_name: str | None = None
    limit_clamped: bool = False


@dataclass(frozen=True)
class ValidatedQuery:
    """Sealed, guard-verified query token accepted by SafeQueryExecutor."""

    intent: QueryIntentSpec
    view_name: str
    sql: str
    params: tuple[Any, ...]
    columns: tuple[str, ...]
    intent_hash: str
    query_hash: str
    policy_version: str
    limit_clamped: bool
    _sealed: bool = True


def _reject(rule: int, code: str, msg: str) -> GuardDecision:
    return GuardDecision(allowed=False, reason_code=code, rule_number=rule, message=msg)


def _flatten_and_predicates(node: exp.Expression) -> list[exp.Expression]:
    """Flatten nested AND conjunctions; reject OR or any other boolean connective."""
    if isinstance(node, exp.And):
        return _flatten_and_predicates(node.this) + _flatten_and_predicates(node.expression)
    return [node]


def _check_delay_rate_expr(node: exp.Expression) -> bool:
    """Check exact template: SUM(late_count) / NULLIF(SUM(delivered_count), 0)."""
    if not isinstance(node, exp.Div):
        return False
    num = node.this
    den = node.expression
    if not isinstance(num, exp.Sum) or not isinstance(num.this, exp.Column):
        return False
    if num.this.table or num.this.name != "late_count":
        return False
    if not isinstance(den, exp.Nullif):
        return False
    if not isinstance(den.this, exp.Sum) or not isinstance(den.this.this, exp.Column):
        return False
    if den.this.this.table or den.this.this.name != "delivered_count":
        return False
    zero_lit = den.expression
    return isinstance(zero_lit, exp.Literal) and not zero_lit.is_string and zero_lit.this == "0"


def _validate_rules_1_to_11(
    candidate_sql: str,
    *,
    allow_literal_filter_values: bool = False,
) -> tuple[GuardDecision, exp.Select | None, str | None, bool]:
    """Execute rules 1 through 11 in strict order."""
    # Rule 1: Length <= 4,096, no empty input, comments, semicolons, parse errors, multi-statements, or non-Select
    if not isinstance(candidate_sql, str) or not candidate_sql.strip():
        return _reject(1, "GUARD_EMPTY_INPUT", "Empty SQL input rejected."), None, None, False
    if len(candidate_sql) > MAX_SQL_LENGTH:
        return (
            _reject(1, "GUARD_SQL_TOO_LONG", f"SQL exceeds {MAX_SQL_LENGTH} characters."),
            None,
            None,
            False,
        )
    if COMMENT_PATTERN.search(candidate_sql):
        return _reject(1, "GUARD_COMMENT_FORBIDDEN", "SQL comments are forbidden."), None, None, False
    if ";" in candidate_sql:
        return (
            _reject(1, "GUARD_MULTI_STATEMENT", "Statement separator ';' is forbidden."),
            None,
            None,
            False,
        )

    try:
        parsed_list = sqlglot.parse(candidate_sql, read="postgres")
    except ParseError as exc:
        return _reject(1, "GUARD_PARSE_ERROR", f"PostgreSQL parse error: {exc}"), None, None, False

    if not parsed_list or len(parsed_list) != 1 or parsed_list[0] is None:
        return (
            _reject(1, "GUARD_NOT_SINGLE_STATEMENT", "Exactly one SELECT statement is required."),
            None,
            None,
            False,
        )

    root = parsed_list[0]
    if not isinstance(root, exp.Select):
        return (
            _reject(1, "GUARD_NON_SELECT", f"Top-level statement must be Select, got {type(root).__name__}."),
            None,
            None,
            False,
        )

    # Rule 2 & Rule 5 early structural checks on root Select & every node recursively
    for arg_name in FORBIDDEN_SELECT_ARGS:
        val = root.args.get(arg_name)
        if val:
            rule = 2 if arg_name in {"into", "locks"} else 5
            return (
                _reject(rule, f"GUARD_FORBIDDEN_CLAUSE_{arg_name.upper()}", f"Forbidden clause: {arg_name}"),
                None,
                None,
                False,
            )

    # Walk EVERY node in the AST
    nested_selects = 0
    table_nodes: list[exp.Table] = []
    for node in root.walk():
        if getattr(node, "comments", None):
            return _reject(1, "GUARD_COMMENT_FORBIDDEN", "AST comments are forbidden."), None, None, False

        if isinstance(node, exp.Select):
            nested_selects += 1
            if nested_selects > 1:
                return _reject(5, "GUARD_SUBQUERY_FORBIDDEN", "Nested SELECT / subquery is forbidden."), None, None, False

        # Rule 4: Wildcards, table aliases, and quoted identifiers
        if isinstance(node, exp.Star):
            return _reject(4, "GUARD_WILDCARD_FORBIDDEN", "Wildcard '*' is forbidden."), None, None, False
        if isinstance(node, exp.TableAlias):
            return _reject(4, "GUARD_TABLE_ALIAS_FORBIDDEN", "Table aliases are forbidden."), None, None, False
        if isinstance(node, exp.Identifier) and node.quoted:
            return _reject(4, "GUARD_QUOTED_IDENTIFIER", "Quoted identifiers are forbidden."), None, None, False

        # Rule 5: Joins, CTEs, subqueries, set ops, windows, distinct, having, offset, fetch
        if isinstance(
            node,
            (
                exp.Join,
                exp.With,
                exp.CTE,
                exp.Subquery,
                exp.Union,
                exp.Intersect,
                exp.Except,
                exp.Window,
                exp.Distinct,
                exp.Having,
                exp.Offset,
                exp.Fetch,
                exp.TableSample,
                exp.Lateral,
            ),
        ):
            return (
                _reject(5, "GUARD_FORBIDDEN_CONSTRUCT", f"Forbidden SQL construct: {type(node).__name__}"),
                None,
                None,
                False,
            )

        # Rule 2: DDL/DML/session/transaction/cast/arbitrary function/unknown syntax
        if not isinstance(node, ALLOWED_NODE_TYPES):
            if isinstance(node, exp.Or):
                return (
                    _reject(9, "GUARD_OR_FILTER_FORBIDDEN", "Only AND conjunctions are allowed in WHERE."),
                    None,
                    None,
                    False,
                )
            if isinstance(node, (exp.Neg, exp.Var)):
                # Could be LIMIT -1 or LIMIT ALL
                return (
                    _reject(11, "GUARD_INVALID_LIMIT_OR_EXPR", f"Forbidden literal/var expression: {type(node).__name__}"),
                    None,
                    None,
                    False,
                )
            if isinstance(node, (exp.Cast, exp.TryCast, exp.Func, exp.Anonymous, exp.Add, exp.Sub, exp.Mul)):
                return (
                    _reject(8, "GUARD_FORBIDDEN_EXPRESSION", f"Forbidden function or expression: {type(node).__name__}"),
                    None,
                    None,
                    False,
                )
            return (
                _reject(2, "GUARD_FORBIDDEN_NODE", f"Forbidden AST node type: {type(node).__name__}"),
                None,
                None,
                False,
            )

        if isinstance(node, exp.Table):
            table_nodes.append(node)

    # Rule 3: Exactly one FROM base table, strictly sem.v_monthly_state or sem.v_monthly_category
    from_clause = root.args.get("from_")
    if not isinstance(from_clause, exp.From) or not isinstance(from_clause.this, exp.Table):
        return _reject(3, "GUARD_INVALID_FROM", "Query must contain exactly one FROM base table."), None, None, False
    if len(table_nodes) != 1:
        return _reject(3, "GUARD_MULTIPLE_TABLES", "Exactly one base table is permitted."), None, None, False

    table_node = table_nodes[0]
    if table_node.catalog:
        return _reject(3, "GUARD_CROSS_DATABASE", "Cross-database table references are forbidden."), None, None, False

    schema_name = (table_node.db or "").lower()
    tbl_name = (table_node.name or "").lower()

    # Rule 4: Reject system schemas, raw/dw/ml/audit tables, table aliases
    if schema_name in FORBIDDEN_SCHEMA_TOKENS or tbl_name.startswith("pg_"):
        return (
            _reject(4, "GUARD_UNAUTHORIZED_SCHEMA", f"Access to schema/table {schema_name}.{tbl_name} is forbidden."),
            None,
            None,
            False,
        )
    if table_node.alias:
        return _reject(4, "GUARD_TABLE_ALIAS_FORBIDDEN", "Table aliases are forbidden."), None, None, False

    full_view = f"{schema_name}.{tbl_name}" if schema_name else tbl_name
    if full_view not in ALLOWED_VIEWS:
        return (
            _reject(3, "GUARD_UNAUTHORIZED_TABLE", f"Table {full_view!r} is not in the published semantic views."),
            None,
            None,
            False,
        )

    allowed_cols = ALLOWED_VIEWS[full_view]
    view_dim = VIEW_DIMENSION[full_view]

    # Rule 6, 7, 8: Validate projections strictly
    projected_dims: list[str] = []
    projected_metrics: list[str] = []
    for proj in root.expressions:
        if isinstance(proj, exp.Column):
            if proj.table:
                return _reject(4, "GUARD_QUALIFIED_COLUMN", "Table-qualified column references are forbidden."), None, None, False
            col_name = proj.name
            if col_name not in {"month", view_dim}:
                return (
                    _reject(6, "GUARD_INVALID_PROJECTION_COL", f"Column {col_name!r} is not an allowed dimension for {full_view}."),
                    None,
                    None,
                    False,
                )
            if col_name in projected_dims:
                return _reject(7, "GUARD_DUPLICATE_PROJECTION", f"Duplicate projected column: {col_name}"), None, None, False
            projected_dims.append(col_name)
        elif isinstance(proj, exp.Alias):
            alias_name = proj.alias
            inner = proj.this
            if isinstance(inner, exp.Sum):
                if not isinstance(inner.this, exp.Column) or inner.this.table:
                    return _reject(7, "GUARD_INVALID_SUM", "SUM must wrap a single allowed metric column."), None, None, False
                sum_col = inner.this.name
                if sum_col not in ALLOWED_SUM_METRICS or sum_col not in allowed_cols:
                    return _reject(6, "GUARD_UNAUTHORIZED_COLUMN", f"Column {sum_col!r} cannot be summed."), None, None, False
                if alias_name != sum_col:
                    return _reject(8, "GUARD_ALIAS_SHADOWING", f"Alias {alias_name!r} must match metric {sum_col!r}."), None, None, False
                projected_metrics.append(alias_name)
            elif _check_delay_rate_expr(inner):
                if alias_name != "delay_rate":
                    return _reject(8, "GUARD_ALIAS_SHADOWING", "delay_rate expression must use alias 'delay_rate'."), None, None, False
                projected_metrics.append("delay_rate")
            else:
                return _reject(7, "GUARD_INVALID_PROJECTION_EXPR", "Projection does not match allowed SUM or delay_rate template."), None, None, False
        else:
            return _reject(7, "GUARD_INVALID_PROJECTION", f"Unsupported projection node: {type(proj).__name__}"), None, None, False

    if "month" not in projected_dims or len(projected_metrics) != 1:
        return (
            _reject(7, "GUARD_INVALID_SELECT_SHAPE", "SELECT must project 'month' (optional view dimension) and exactly one metric."),
            None,
            None,
            False,
        )

    # Rule 9: WHERE must be AND-only with month >= %s, month < %s, and optional <view_dim> = %s
    where_clause = root.args.get("where")
    if not isinstance(where_clause, exp.Where):
        return _reject(9, "GUARD_MISSING_WHERE", "WHERE clause with month bounds is required."), None, None, False

    preds = _flatten_and_predicates(where_clause.this)
    seen_gte = False
    seen_lt = False
    seen_dim_eq = False
    for pred in preds:
        if isinstance(pred, exp.GTE):
            if not isinstance(pred.this, exp.Column) or pred.this.table or pred.this.name != "month":
                return _reject(9, "GUARD_INVALID_WHERE_PREDICATE", "GTE filter only permitted on 'month'."), None, None, False
            rhs = pred.expression
            if not (isinstance(rhs, exp.Placeholder) or (allow_literal_filter_values and isinstance(rhs, exp.Literal) and rhs.is_string)):
                return _reject(9, "GUARD_UNPARAMETERIZED_FILTER", "Filter value must use driver parameter placeholder."), None, None, False
            if seen_gte:
                return _reject(9, "GUARD_DUPLICATE_FILTER", "Duplicate month >= filter."), None, None, False
            seen_gte = True
        elif isinstance(pred, exp.LT):
            if not isinstance(pred.this, exp.Column) or pred.this.table or pred.this.name != "month":
                return _reject(9, "GUARD_INVALID_WHERE_PREDICATE", "LT filter only permitted on 'month'."), None, None, False
            rhs = pred.expression
            if not (isinstance(rhs, exp.Placeholder) or (allow_literal_filter_values and isinstance(rhs, exp.Literal) and rhs.is_string)):
                return _reject(9, "GUARD_UNPARAMETERIZED_FILTER", "Filter value must use driver parameter placeholder."), None, None, False
            if seen_lt:
                return _reject(9, "GUARD_DUPLICATE_FILTER", "Duplicate month < filter."), None, None, False
            seen_lt = True
        elif isinstance(pred, exp.EQ):
            if not isinstance(pred.this, exp.Column) or pred.this.table or pred.this.name != view_dim:
                return (
                    _reject(6, "GUARD_INVALID_FILTER_COLUMN", f"Equality filter only permitted on view dimension {view_dim!r}."),
                    None,
                    None,
                    False,
                )
            rhs = pred.expression
            if not (isinstance(rhs, exp.Placeholder) or (allow_literal_filter_values and isinstance(rhs, exp.Literal) and rhs.is_string)):
                return _reject(9, "GUARD_UNPARAMETERIZED_FILTER", "Dimension filter must use driver parameter placeholder."), None, None, False
            if seen_dim_eq:
                return _reject(9, "GUARD_DUPLICATE_FILTER", "Duplicate dimension equality filter."), None, None, False
            seen_dim_eq = True
        else:
            return _reject(9, "GUARD_INVALID_WHERE_OP", f"Disallowed WHERE predicate: {type(pred).__name__}"), None, None, False

    if not (seen_gte and seen_lt):
        return _reject(9, "GUARD_INCOMPLETE_MONTH_RANGE", "WHERE must specify both month >= and month < bounds."), None, None, False

    # Rule 10: GROUP BY must match projected non-aggregated dimensions exactly; ORDER BY uses projected cols/metric only
    group_clause = root.args.get("group")
    if not isinstance(group_clause, exp.Group):
        return _reject(10, "GUARD_MISSING_GROUP_BY", "GROUP BY is required."), None, None, False

    group_cols: list[str] = []
    for g_expr in group_clause.expressions:
        if not isinstance(g_expr, exp.Column) or g_expr.table:
            return _reject(10, "GUARD_INVALID_GROUP_BY", "GROUP BY must contain bare dimension columns only."), None, None, False
        group_cols.append(g_expr.name)

    if group_cols != projected_dims:
        return (
            _reject(10, "GUARD_GROUP_BY_MISMATCH", f"GROUP BY {group_cols} must exactly match projected dimensions {projected_dims}."),
            None,
            None,
            False,
        )

    order_clause = root.args.get("order")
    if not isinstance(order_clause, exp.Order) or not order_clause.expressions:
        return _reject(10, "GUARD_MISSING_ORDER_BY", "ORDER BY with deterministic ordering is required."), None, None, False

    allowed_order_cols = set(projected_dims) | set(projected_metrics)
    for o_expr in order_clause.expressions:
        if not isinstance(o_expr, exp.Ordered):
            return _reject(10, "GUARD_INVALID_ORDER_BY", "Invalid ORDER BY expression."), None, None, False
        target = o_expr.this
        if isinstance(target, exp.Literal):
            return _reject(10, "GUARD_POSITIONAL_ORDER_BY", "Positional ORDER BY integers are forbidden."), None, None, False
        if not isinstance(target, exp.Column) or target.table or target.name not in allowed_order_cols:
            return _reject(10, "GUARD_INVALID_ORDER_COL", f"ORDER BY column not in allowed projected set {sorted(allowed_order_cols)}."), None, None, False

    # Rule 11: Enforce LIMIT <= 200 (inject 200 if absent, clamp positive int > 200, reject <=0/placeholder/ALL/expr)
    limit_clamped = False
    limit_clause = root.args.get("limit")
    if limit_clause is None:
        root.set("limit", exp.Limit(expression=exp.Literal.number(MAX_LIMIT)))
        limit_clamped = True
    else:
        lim_expr = limit_clause.expression
        if not isinstance(lim_expr, exp.Literal) or lim_expr.is_string:
            return _reject(11, "GUARD_INVALID_LIMIT", "LIMIT must be a positive integer literal."), None, None, False
        try:
            lim_val = int(lim_expr.this)
            if str(lim_val) != str(lim_expr.this):
                raise ValueError("non-integer")
        except ValueError:
            return _reject(11, "GUARD_INVALID_LIMIT", "LIMIT must be an integer literal."), None, None, False
        if lim_val <= 0:
            return _reject(11, "GUARD_NON_POSITIVE_LIMIT", "LIMIT must be strictly positive."), None, None, False
        if lim_val > MAX_LIMIT:
            root.set("limit", exp.Limit(expression=exp.Literal.number(MAX_LIMIT)))
            limit_clamped = True

    normalized_sql = root.sql(dialect="postgres")
    return (
        GuardDecision(
            allowed=True,
            reason_code="OK",
            rule_number=11,
            message="Passed AST rules 1-11.",
            normalized_sql=normalized_sql,
            view_name=full_view,
            limit_clamped=limit_clamped,
        ),
        root,
        full_view,
        limit_clamped,
    )


def inspect_raw_sql(
    candidate_sql: str,
    *,
    allow_literal_filter_values: bool = False,
) -> GuardDecision:
    """Audit raw SQL against rules 1-11 without executing anything (used for tests & Eval System A)."""
    decision, _, _, _ = _validate_rules_1_to_11(
        candidate_sql,
        allow_literal_filter_values=allow_literal_filter_values,
    )
    return decision


def validate_and_seal_query(
    candidate_sql: str,
    intent: QueryIntentSpec,
    catalog: MetricCatalog,
) -> ValidatedQuery:
    """Run all 12 AST validation rules, verify canonical AST equivalence, re-emit, and seal."""
    decision, cand_ast, _, limit_clamped = _validate_rules_1_to_11(
        candidate_sql, allow_literal_filter_values=False
    )
    if not decision.allowed or cand_ast is None:
        raise SqlGuardError(decision.reason_code, decision.message, decision.rule_number)

    # Rule 12: Compile canonical server AST for validated intent (with clamped limit if applicable)
    effective_limit = min(int(intent.limit), MAX_LIMIT)
    cand_limit_val = int(cand_ast.args["limit"].expression.this)
    expected_limit = min(effective_limit, MAX_LIMIT) if limit_clamped else effective_limit

    canonical_intent = QueryIntentSpec(
        metric=intent.metric,
        dimension=intent.dimension,
        start_month=intent.start_month,
        end_month=intent.end_month,
        filter_value=intent.filter_value,
        sort=intent.sort,
        limit=expected_limit,
    )
    compiled = compile_intent(canonical_intent, catalog)

    # Re-parse candidate normalized SQL to ensure identical sqlglot internal flags
    cand_norm_sql = cand_ast.sql(dialect="postgres")
    cand_reparsed = sqlglot.parse_one(cand_norm_sql, read="postgres")
    if cand_limit_val != expected_limit or cand_reparsed != compiled.ast:
        raise SqlGuardError(
            "GUARD_CANONICAL_MISMATCH",
            "Candidate AST does not exactly match the server-compiled canonical AST.",
            12,
        )

    # Re-generate SQL from verified canonical AST and verify one final time
    final_sql = compiled.ast.sql(dialect="postgres")
    recheck = sqlglot.parse_one(final_sql, read="postgres")
    if recheck != compiled.ast:
        raise SqlGuardError(
            "GUARD_REPARSE_MISMATCH",
            "Final re-parsed AST diverged from canonical AST.",
            12,
        )

    query_hash = hashlib.sha256(final_sql.encode("utf-8")).hexdigest()[:16]
    return ValidatedQuery(
        intent=canonical_intent,
        view_name=compiled.view_name,
        sql=final_sql,
        params=compiled.params,
        columns=compiled.columns,
        intent_hash=canonical_intent.intent_hash(),
        query_hash=query_hash,
        policy_version=POLICY_VERSION,
        limit_clamped=limit_clamped,
    )
