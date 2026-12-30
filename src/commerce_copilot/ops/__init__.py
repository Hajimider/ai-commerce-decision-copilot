"""Operational decision analytics, cost-sensitivity, and fulfillment tradeoff reporting."""

from commerce_copilot.ops.business_tradeoffs import (
    AST_GUARDRAIL_BOUNDARY_MATRIX,
    BusinessTradeoffBundle,
    build_fulfillment_funnel,
    build_ops_worklist_sample,
    compute_censoring_window_impact,
    compute_order_strategy_comparison,
    compute_sensitivity_grid,
    render_business_tradeoff_report,
    run_business_tradeoffs_from_snapshot,
    wilson_ci,
)

__all__ = [
    "AST_GUARDRAIL_BOUNDARY_MATRIX",
    "BusinessTradeoffBundle",
    "build_fulfillment_funnel",
    "build_ops_worklist_sample",
    "compute_censoring_window_impact",
    "compute_order_strategy_comparison",
    "compute_sensitivity_grid",
    "render_business_tradeoff_report",
    "run_business_tradeoffs_from_snapshot",
    "wilson_ci",
]
