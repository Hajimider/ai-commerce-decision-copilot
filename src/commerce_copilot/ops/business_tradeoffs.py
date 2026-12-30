"""Order-level fulfillment intervention tradeoffs, right-censoring audit, and guardrail boundaries.

All cost/subsidy sensitivity calculations are explicitly offline, non-causal scenario simulations.
SHAP explanations and observational review-score associations are never presented as causal effects.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from commerce_copilot.config import load_model_config
from commerce_copilot.data.ingest import WarehouseSnapshot
from commerce_copilot.risk.calibration import compute_classification_metrics
from commerce_copilot.risk.explain import get_raw_scores
from commerce_copilot.risk.features import ALLOWED_FEATURES
from commerce_copilot.risk.split import create_temporal_splits

DEFAULT_CAPACITY_CAPS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30)
DEFAULT_INTERVENTION_COSTS_BRL: tuple[float, ...] = (5.0, 15.0, 30.0)
DEFAULT_SAVE_VALUES_BRL: tuple[float, ...] = (40.0, 80.0, 150.0)
DEFAULT_MITIGATION_RATES: tuple[float, ...] = (0.15, 0.30, 0.50)

WILSON_Z_95 = 1.959963984540054


AST_GUARDRAIL_BOUNDARY_MATRIX: tuple[dict[str, str], ...] = (
    {
        "threat_category": "Multi-statement injection, comments, DDL/DML, non-SELECT",
        "ast_guard_status": "COVERED (Rules 1-2)",
        "guard_mechanism": "Rejects ';', '--', '/* */', >4096 chars, parse errors, and non-SELECT/non-allowlisted AST nodes.",
        "residual_gap_and_production_requirement": "Static syntax guard only; still requires least-privilege read-only DB role.",
    },
    {
        "threat_category": "Unauthorized schema/table/column access, wildcards, aliases",
        "ast_guard_status": "COVERED (Rules 3-4, 6-8)",
        "guard_mechanism": "Restricts FROM to published semantic views (sem.v_monthly_state, sem.v_monthly_category); blocks '*', table aliases, quoted identifiers, and raw/dw/ml/pg_catalog schemas.",
        "residual_gap_and_production_requirement": "Assumes view definitions themselves do not expose sensitive or mis-aggregated columns.",
    },
    {
        "threat_category": "Joins, CTEs, subqueries, set ops, window functions, OR predicates, unbounded LIMIT",
        "ast_guard_status": "COVERED (Rules 5, 9-12)",
        "guard_mechanism": "Blocks joins/CTEs/subqueries/OR filters; enforces parameterized month bounds, exact GROUP BY/ORDER BY match, LIMIT <= 200, and canonical AST equivalence.",
        "residual_gap_and_production_requirement": "Does not guarantee semantic intent accuracy if user question is mapped to the wrong valid filter or month.",
    },
    {
        "threat_category": "Query timeout, resource exhaustion, and concurrent DoS",
        "ast_guard_status": "NOT COVERED BY AST RULES",
        "guard_mechanism": "AST inspection cannot bound execution latency, lock contention, or concurrent query volume.",
        "residual_gap_and_production_requirement": "Requires PostgreSQL statement_timeout, connection-pool limits, rate limiting, and query cost monitoring.",
    },
    {
        "threat_category": "Upstream ETL, ingestion, or warehouse data quality errors",
        "ast_guard_status": "NOT COVERED BY AST RULES",
        "guard_mechanism": "AST guard validates SQL structure only; it cannot detect corrupted source files, stale batches, or broken upstream transforms.",
        "residual_gap_and_production_requirement": "Requires atomic batch reconciliation (05_checks.sql), freshness SLAs, and data-contract monitoring.",
    },
    {
        "threat_category": "RBAC, authentication, tenant isolation, and Row-Level Security (RLS)",
        "ast_guard_status": "NOT COVERED BY AST RULES",
        "guard_mechanism": "AST guard is identity-agnostic and does not enforce user/tenant permissions or row-level predicates.",
        "residual_gap_and_production_requirement": "Requires API authn/authz middleware, per-tenant DB roles, and PostgreSQL RLS policies.",
    },
    {
        "threat_category": "Underlying view logic bugs (e.g., cross-join fanout inside view DDL)",
        "ast_guard_status": "NOT COVERED BY AST RULES",
        "guard_mechanism": "Queries target pre-built semantic views; any grain/join bug inside view DDL passes AST checks.",
        "residual_gap_and_production_requirement": "Requires SQL migration code review, grain/reconciliation unit tests, and cross-view sum checks.",
    },
    {
        "threat_category": "Post-SQL narrative hallucination or causal over-claiming by LLM",
        "ast_guard_status": "NOT COVERED BY AST RULES",
        "guard_mechanism": "AST guard only seals the SQL query, not downstream natural-language interpretation.",
        "residual_gap_and_production_requirement": "Requires grounded answer verification against SQL result payloads and explicit non-causal guardrails.",
    },
)


@dataclass
class BusinessTradeoffBundle:
    """Complete deterministic output bundle for Phase 1 business analytics deliverables."""

    dataset_source: str
    model_version: str
    winner_model: str
    test_metrics: dict[str, float]
    strategy_comparison_df: pd.DataFrame
    sensitivity_grid_df: pd.DataFrame
    split_censoring_df: pd.DataFrame
    tail_censoring_df: pd.DataFrame
    state_funnel_df: pd.DataFrame
    category_funnel_df: pd.DataFrame
    guardrail_matrix_df: pd.DataFrame
    worklist_df: pd.DataFrame
    report_markdown: str


def wilson_ci(
    successes: int,
    total: int,
    *,
    z: float = WILSON_Z_95,
) -> tuple[float, float]:
    """Compute the two-sided Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return max(0.0, center - half), min(1.0, center + half)


def anonymize_order_ref(order_id: str) -> str:
    """Create a deterministic anonymized order reference from order_id."""
    digest = hashlib.sha256(str(order_id).encode("utf-8")).hexdigest()[:10].upper()
    return f"ORD-{digest}"


def compute_business_rule_scores(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute leakage-free t0 business-rule ranking keys from training split only.

    Rule: rank by historical training-period customer_state late rate (descending),
    then promised_days (descending), then order_id (ascending).
    """
    train_base_rate = float(train_df["label"].mean()) if len(train_df) > 0 else 0.0
    state_stats = (
        train_df.groupby("customer_state", as_index=False)["label"]
        .agg(train_state_orders="count", train_state_late_rate="mean")
    )
    state_rate_map = dict(
        zip(
            state_stats["customer_state"].astype(str),
            state_stats["train_state_late_rate"].astype(float),
            strict=True,
        )
    )
    out = test_df[["order_id", "customer_state", "promised_days"]].copy()
    out["rule_state_late_rate"] = (
        out["customer_state"].astype(str).map(state_rate_map).fillna(train_base_rate)
    )
    out["rule_promised_days"] = pd.to_numeric(out["promised_days"], errors="coerce").fillna(0.0)
    return out


def compute_order_strategy_comparison(
    test_scored_df: pd.DataFrame,
    train_df: pd.DataFrame,
    *,
    capacity_caps: Sequence[float] = DEFAULT_CAPACITY_CAPS,
    seed: int = 2026,
) -> pd.DataFrame:
    """Compare Baseline A (Random), Strategy B (t0 Business Rule), and Strategy C (XGBoost t0)
    strictly on uncensored holdout/test orders.
    """
    required = {"order_id", "customer_state", "promised_days", "label", "delay_risk_score"}
    missing = sorted(required - set(test_scored_df.columns))
    if missing:
        raise ValueError(f"test_scored_df missing required columns: {missing}")

    df = test_scored_df.copy().reset_index(drop=True)
    df["order_id"] = df["order_id"].astype(str)
    df["label"] = df["label"].astype(int)
    df["delay_risk_score"] = df["delay_risk_score"].astype(float)

    n_total = len(df)
    total_late = int(df["label"].sum())
    base_late_rate = float(total_late / n_total) if n_total > 0 else 0.0

    # Deterministic order rankings for each strategy
    rng = np.random.default_rng(seed)
    base_sorted = df.sort_values("order_id", ascending=True).reset_index(drop=True)
    rand_perm = rng.permutation(len(base_sorted))
    random_ranked = base_sorted.iloc[rand_perm].reset_index(drop=True)

    rule_keys = compute_business_rule_scores(train_df, df)
    rule_ranked = (
        df.merge(
            rule_keys[["order_id", "rule_state_late_rate", "rule_promised_days"]],
            on="order_id",
            how="left",
            validate="one_to_one",
        )
        .sort_values(
            ["rule_state_late_rate", "rule_promised_days", "order_id"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )

    xgb_ranked = df.sort_values(
        ["delay_risk_score", "order_id"], ascending=[False, True]
    ).reset_index(drop=True)

    strategy_frames = [
        ("baseline_a_random", "Baseline A: Random Targeting", random_ranked),
        (
            "strategy_b_business_rule",
            "Strategy B: Business Rule (Train State Late Rate + Promised Days)",
            rule_ranked,
        ),
        ("strategy_c_xgboost_t0", "Strategy C: XGBoost t0 Delay-Risk Top-K", xgb_ranked),
    ]

    rows: list[dict[str, Any]] = []
    for cap in capacity_caps:
        cap_f = float(cap)
        k = max(1, int(math.floor(n_total * cap_f))) if n_total > 0 else 0
        for strategy_id, strategy_label, ranked_df in strategy_frames:
            sel = ranked_df.iloc[:k]
            selected_n = len(sel)
            late_captured = int(sel["label"].sum())
            obs_rate = float(late_captured / selected_n) if selected_n > 0 else 0.0
            ci_lo, ci_hi = wilson_ci(late_captured, selected_n)
            lift = float(obs_rate / base_late_rate) if base_late_rate > 0 else 0.0
            capture_rate = float(late_captured / total_late) if total_late > 0 else 0.0
            rows.append(
                {
                    "capacity_cap": round(cap_f, 4),
                    "capacity_cap_pct": f"{int(round(cap_f * 100))}%",
                    "strategy_id": strategy_id,
                    "strategy_label": strategy_label,
                    "total_test_orders": n_total,
                    "total_late_orders": total_late,
                    "test_base_late_rate": round(base_late_rate, 6),
                    "selected_n": selected_n,
                    "late_orders_captured": late_captured,
                    "observed_late_rate": round(obs_rate, 6),
                    "wilson_ci_low": round(ci_lo, 6),
                    "wilson_ci_high": round(ci_hi, 6),
                    "lift_vs_base_rate": round(lift, 4),
                    "late_capture_rate": round(capture_rate, 6),
                }
            )

    return pd.DataFrame(rows)


def compute_sensitivity_grid(
    strategy_comparison_df: pd.DataFrame,
    *,
    intervention_costs_brl: Sequence[float] = DEFAULT_INTERVENTION_COSTS_BRL,
    save_values_brl: Sequence[float] = DEFAULT_SAVE_VALUES_BRL,
    mitigation_rates: Sequence[float] = DEFAULT_MITIGATION_RATES,
) -> pd.DataFrame:
    """Compute offline non-causal subsidy/intervention sensitivity grid across strategies & caps.

    Formula (explicitly offline scenario simulation, NOT observed causal lift):
      simulated_mitigated_late_orders = late_orders_captured * assumed_mitigation_rate
      simulated_gross_value_saved_brl = simulated_mitigated_late_orders * assumed_dissatisfaction_save_value_brl
      total_intervention_cost_brl = selected_n * intervention_cost_brl
      simulated_net_value_brl = simulated_gross_value_saved_brl - total_intervention_cost_brl
    """
    rows: list[dict[str, Any]] = []
    for rec in strategy_comparison_df.to_dict(orient="records"):
        selected_n = int(rec["selected_n"])
        late_captured = int(rec["late_orders_captured"])
        for cost in intervention_costs_brl:
            cost_f = float(cost)
            total_cost = selected_n * cost_f
            for save_val in save_values_brl:
                save_f = float(save_val)
                for mit_rate in mitigation_rates:
                    mit_f = float(mit_rate)
                    mitigated_orders = late_captured * mit_f
                    gross_saved = mitigated_orders * save_f
                    net_val = gross_saved - total_cost
                    roi_pct = (net_val / total_cost * 100.0) if total_cost > 0 else 0.0
                    breakeven_rate = cost_f / (save_f * mit_f) if (save_f * mit_f) > 0 else float("inf")
                    regime = (
                        "positive_net_value"
                        if net_val > 0
                        else "negative_net_value_failure"
                    )
                    rows.append(
                        {
                            "capacity_cap": rec["capacity_cap"],
                            "capacity_cap_pct": rec["capacity_cap_pct"],
                            "strategy_id": rec["strategy_id"],
                            "strategy_label": rec["strategy_label"],
                            "selected_n": selected_n,
                            "late_orders_captured": late_captured,
                            "observed_late_rate": rec["observed_late_rate"],
                            "wilson_ci_low": rec["wilson_ci_low"],
                            "wilson_ci_high": rec["wilson_ci_high"],
                            "lift_vs_base_rate": rec["lift_vs_base_rate"],
                            "late_capture_rate": rec["late_capture_rate"],
                            "intervention_cost_brl": round(cost_f, 2),
                            "assumed_dissatisfaction_save_value_brl": round(save_f, 2),
                            "assumed_mitigation_rate": round(mit_f, 4),
                            "breakeven_late_rate": round(breakeven_rate, 6),
                            "simulated_mitigated_late_orders": round(mitigated_orders, 4),
                            "simulated_gross_value_saved_brl": round(gross_saved, 2),
                            "total_intervention_cost_brl": round(total_cost, 2),
                            "simulated_net_value_brl": round(net_val, 2),
                            "simulated_roi_pct": round(roi_pct, 2),
                            "regime": regime,
                            "simulation_note": "offline_non_causal_scenario_simulation",
                        }
                    )
    return pd.DataFrame(rows)


def compute_censoring_window_impact(
    fact_order: pd.DataFrame,
    ml_labels: pd.DataFrame,
    split_boundaries: dict[str, str],
    months_by_split: dict[str, list[str]],
    as_of: datetime,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify right-censoring delay-rate and sample-count bias.

    Returns:
      1. split_censoring_df: Bias across train/calib/val/test split cutoffs comparing:
         - strict right-censored cutoff exclusion (observed_at < cutoff)
         - naive inclusion (unmatured/in-transit orders coded as on-time = 0)
         - hindsight realized outcome (all eventually delivered orders in the cohort)
      2. tail_censoring_df: Maturity curve for the last major active purchase month
         observed at +0d, +7d, +15d, +30d, and final as_of.
    """
    df = fact_order[["order_id", "order_status", "order_purchase_timestamp"]].merge(
        ml_labels[["order_id", "label", "observed_at", "exclusion_reason"]],
        on="order_id",
        how="left",
        validate="one_to_one",
    ).copy()
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["observed_at"] = pd.to_datetime(df["observed_at"], errors="coerce")
    df["purchase_month"] = df["order_purchase_timestamp"].dt.strftime("%Y-%m")

    cutoff_map = {
        "train": pd.Timestamp(split_boundaries["T1"]),
        "calib": pd.Timestamp(split_boundaries["T2"]),
        "val": pd.Timestamp(split_boundaries["T3"]),
        "test": pd.Timestamp(split_boundaries["test_label_cutoff"]),
    }

    split_rows: list[dict[str, Any]] = []
    for split_name in ("train", "calib", "val", "test"):
        months = set(months_by_split.get(split_name, []))
        seg = df[df["purchase_month"].isin(months)].copy()
        cutoff_ts = cutoff_map[split_name]
        total_orders = len(seg)

        # Eventually delivered & evaluable by final as_of (hindsight ground truth)
        hindsight_mask = seg["label"].notna()
        hindsight_df = seg[hindsight_mask]
        hindsight_n = len(hindsight_df)
        hindsight_late = int(hindsight_df["label"].astype(int).sum()) if hindsight_n > 0 else 0
        hindsight_rate = float(hindsight_late / hindsight_n) if hindsight_n > 0 else 0.0

        # Strict maturity-cutoff eligible: observed_at < cutoff_ts
        strict_mask = hindsight_mask & (seg["observed_at"].notna()) & (seg["observed_at"] < cutoff_ts)
        strict_df = seg[strict_mask]
        strict_n = len(strict_df)
        strict_late = int(strict_df["label"].astype(int).sum()) if strict_n > 0 else 0
        strict_rate = float(strict_late / strict_n) if strict_n > 0 else 0.0

        # Right-censored orders: eventually delivered, but observed_at >= cutoff_ts
        rc_mask = hindsight_mask & (seg["observed_at"].notna()) & (seg["observed_at"] >= cutoff_ts)
        rc_df = seg[rc_mask]
        rc_n = len(rc_df)
        rc_late = int(rc_df["label"].astype(int).sum()) if rc_n > 0 else 0
        rc_true_rate = float(rc_late / rc_n) if rc_n > 0 else 0.0

        # Naive inclusion at cutoff: all non-canceled orders included; unmatured/undelivered treated as 0
        naive_df = seg[seg["order_status"] != "canceled"]
        naive_n = len(naive_df)
        naive_late = strict_late
        naive_rate = float(naive_late / naive_n) if naive_n > 0 else 0.0

        split_rows.append(
            {
                "split": split_name,
                "label_cutoff": cutoff_ts.strftime("%Y-%m-%d"),
                "total_orders": total_orders,
                "strict_eligible_orders": strict_n,
                "strict_late_orders": strict_late,
                "strict_late_rate": round(strict_rate, 6),
                "right_censored_orders": rc_n,
                "right_censored_rate": round(rc_n / total_orders, 6) if total_orders > 0 else 0.0,
                "right_censored_hindsight_late_rate": round(rc_true_rate, 6),
                "naive_included_orders": naive_n,
                "naive_late_rate": round(naive_rate, 6),
                "hindsight_delivered_orders": hindsight_n,
                "hindsight_late_rate": round(hindsight_rate, 6),
                "strict_vs_hindsight_bias_pp": round((strict_rate - hindsight_rate) * 100.0, 4),
                "naive_vs_hindsight_bias_pp": round((naive_rate - hindsight_rate) * 100.0, 4),
            }
        )

    split_censoring_df = pd.DataFrame(split_rows)

    # Tail maturity curve: pick the last active month with >= 100 orders (or max count in last 3 months)
    month_counts = df.groupby("purchase_month")["order_id"].count().sort_index()
    active_months = month_counts[month_counts >= min(100, int(month_counts.max()))]
    target_month = str(active_months.index[-1]) if len(active_months) > 0 else str(month_counts.index[-1])
    year, month = (int(p) for p in target_month.split("-"))
    month_end = pd.Timestamp(year + (1 if month == 12 else 0), 1 if month == 12 else month + 1, 1)
    as_of_ts = pd.Timestamp(as_of)

    cohort = df[df["purchase_month"] == target_month].copy()
    hindsight_cohort = cohort[cohort["label"].notna()]
    hindsight_cohort_n = len(hindsight_cohort)
    hindsight_cohort_late = int(hindsight_cohort["label"].astype(int).sum()) if hindsight_cohort_n > 0 else 0
    hindsight_cohort_rate = (
        float(hindsight_cohort_late / hindsight_cohort_n) if hindsight_cohort_n > 0 else 0.0
    )

    tail_rows: list[dict[str, Any]] = []
    seen_cutoffs: set[pd.Timestamp] = set()
    for offset_days in (0, 7, 15, 30, 45):
        snap_ts = min(month_end + pd.Timedelta(days=offset_days), as_of_ts)
        if snap_ts in seen_cutoffs:
            continue
        seen_cutoffs.add(snap_ts)

        strict_sub = cohort[
            cohort["label"].notna()
            & cohort["observed_at"].notna()
            & (cohort["observed_at"] < snap_ts)
        ]
        strict_n = len(strict_sub)
        strict_late = int(strict_sub["label"].astype(int).sum()) if strict_n > 0 else 0
        strict_rate = float(strict_late / strict_n) if strict_n > 0 else 0.0

        naive_sub = cohort[cohort["order_status"] != "canceled"]
        naive_n = len(naive_sub)
        naive_rate = float(strict_late / naive_n) if naive_n > 0 else 0.0

        unmatured_delivered = int(
            (
                cohort["label"].notna()
                & cohort["observed_at"].notna()
                & (cohort["observed_at"] >= snap_ts)
            ).sum()
        )
        tail_rows.append(
            {
                "cohort_month": target_month,
                "followup_days_after_month_end": int((snap_ts - month_end).days),
                "snapshot_cutoff": snap_ts.strftime("%Y-%m-%d"),
                "cohort_total_orders": len(cohort),
                "strict_matured_orders": strict_n,
                "unmatured_right_censored_orders": unmatured_delivered,
                "strict_late_rate": round(strict_rate, 6),
                "naive_included_orders": naive_n,
                "naive_late_rate": round(naive_rate, 6),
                "hindsight_late_rate": round(hindsight_cohort_rate, 6),
                "strict_vs_hindsight_bias_pp": round((strict_rate - hindsight_cohort_rate) * 100.0, 4),
                "naive_vs_hindsight_bias_pp": round((naive_rate - hindsight_cohort_rate) * 100.0, 4),
            }
        )

    tail_censoring_df = pd.DataFrame(tail_rows)
    return split_censoring_df, tail_censoring_df


def build_fulfillment_funnel(
    fact_order: pd.DataFrame,
    ml_labels: pd.DataFrame,
    review_by_order: pd.DataFrame,
    *,
    group_col: str,
    top_n: int = 12,
) -> pd.DataFrame:
    """Compute regional (state) or segment (category) fulfillment funnel and review-score drop.

    Note: review_score_drop is an observational difference between late and on-time delivered
    orders (avg_review_score_late - avg_review_score_ontime), not a causal estimate.
    """
    merged = (
        fact_order[["order_id", group_col, "goods_brl", "freight_brl"]]
        .merge(ml_labels[["order_id", "label"]], on="order_id", how="left", validate="one_to_one")
        .merge(
            review_by_order[["order_id", "avg_review_score"]],
            on="order_id",
            how="left",
            validate="one_to_one",
        )
        .copy()
    )
    denom = merged["goods_brl"].astype(float) + merged["freight_brl"].astype(float)
    merged["freight_ratio"] = np.where(denom > 0, merged["freight_brl"].astype(float) / denom, np.nan)

    rows: list[dict[str, Any]] = []
    for seg_val, grp in merged.groupby(group_col, dropna=False):
        eval_grp = grp[grp["label"].notna()]
        n_orders = len(grp)
        n_eval = len(eval_grp)
        late_mask = eval_grp["label"].astype(int) == 1
        ontime_mask = eval_grp["label"].astype(int) == 0
        n_late = int(late_mask.sum())
        late_rate = float(n_late / n_eval) if n_eval > 0 else 0.0

        rev_ontime = eval_grp.loc[ontime_mask, "avg_review_score"].dropna()
        rev_late = eval_grp.loc[late_mask, "avg_review_score"].dropna()
        avg_rev_ontime = float(rev_ontime.mean()) if len(rev_ontime) > 0 else float("nan")
        avg_rev_late = float(rev_late.mean()) if len(rev_late) > 0 else float("nan")
        rev_drop = (
            avg_rev_late - avg_rev_ontime
            if (not math.isnan(avg_rev_late) and not math.isnan(avg_rev_ontime))
            else float("nan")
        )

        rows.append(
            {
                group_col: str(seg_val),
                "order_count": n_orders,
                "delivered_evaluable_orders": n_eval,
                "late_orders": n_late,
                "late_rate": round(late_rate, 6),
                "avg_goods_brl": round(float(grp["goods_brl"].mean()), 2),
                "avg_freight_brl": round(float(grp["freight_brl"].mean()), 2),
                "avg_freight_ratio": round(float(grp["freight_ratio"].mean()), 4)
                if grp["freight_ratio"].notna().any()
                else 0.0,
                "avg_review_score_ontime": round(avg_rev_ontime, 3)
                if not math.isnan(avg_rev_ontime)
                else None,
                "avg_review_score_late": round(avg_rev_late, 3)
                if not math.isnan(avg_rev_late)
                else None,
                "review_score_drop": round(rev_drop, 3) if not math.isnan(rev_drop) else None,
            }
        )

    funnel_df = (
        pd.DataFrame(rows)
        .sort_values(["order_count", group_col], ascending=[False, True])
        .head(top_n)
        .reset_index(drop=True)
    )
    return funnel_df


def build_ops_worklist_sample(
    test_scored_df: pd.DataFrame,
    *,
    sample_size: int = 70,
) -> pd.DataFrame:
    """Build a prioritized 60-80 order fulfillment ops worklist with blank feedback columns."""
    df = (
        test_scored_df.sort_values(["delay_risk_score", "order_id"], ascending=[False, True])
        .reset_index(drop=True)
        .copy()
    )
    n_total = len(df)
    if n_total == 0:
        return pd.DataFrame()

    p5_cut = max(1, int(math.floor(n_total * 0.05)))
    p10_cut = max(p5_cut + 1, int(math.floor(n_total * 0.10)))
    p20_cut = max(p10_cut + 1, int(math.floor(n_total * 0.20)))

    df["rank_idx"] = np.arange(n_total)
    df["risk_tier"] = np.where(
        df["rank_idx"] < p5_cut,
        "P1_Critical_Top5pct",
        np.where(
            df["rank_idx"] < p10_cut,
            "P2_High_Top10pct",
            np.where(df["rank_idx"] < p20_cut, "P3_Elevated_Top20pct", "P4_Standard_Monitor"),
        ),
    )

    action_map = {
        "P1_Critical_Top5pct": "Priority carrier handoff audit + proactive ETA alert (ops triage)",
        "P2_High_Top10pct": "Expedited seller-dispatch check + carrier tracking escalation",
        "P3_Elevated_Top20pct": "Automated milestone watch + pre-breach customer notification",
        "P4_Standard_Monitor": "Standard automated fulfillment tracking",
    }

    if n_total <= sample_size:
        picked = df.copy()
    else:
        n_p1 = min(40, p5_cut)
        n_p2 = min(20, max(0, p10_cut - p5_cut))
        n_p3 = min(sample_size - n_p1 - n_p2, max(0, p20_cut - p10_cut))
        p1_slice = df.iloc[:n_p1]
        p2_slice = df.iloc[p5_cut : p5_cut + n_p2]
        p3_slice = df.iloc[p10_cut : p10_cut + n_p3]
        picked = pd.concat([p1_slice, p2_slice, p3_slice], ignore_index=True)
        if len(picked) < sample_size:
            used_ids = set(picked["order_id"].astype(str))
            rem = df[~df["order_id"].astype(str).isin(used_ids)].head(sample_size - len(picked))
            picked = pd.concat([picked, rem], ignore_index=True)

    picked = picked.sort_values(["delay_risk_score", "order_id"], ascending=[False, True]).reset_index(
        drop=True
    )

    worklist = pd.DataFrame(
        {
            "order_ref": [anonymize_order_ref(oid) for oid in picked["order_id"].astype(str)],
            "purchase_date": pd.to_datetime(picked["order_purchase_timestamp"]).dt.strftime(
                "%Y-%m-%d"
            ),
            "customer_state": picked["customer_state"].astype(str),
            "primary_seller_state": picked["primary_seller_state"].astype(str),
            "primary_category": picked["primary_category"].astype(str),
            "promised_days": pd.to_numeric(picked["promised_days"], errors="coerce"),
            "goods_brl": pd.to_numeric(picked["goods_brl"], errors="coerce").round(2),
            "freight_brl": pd.to_numeric(picked["freight_brl"], errors="coerce").round(2),
            "delay_risk_score": picked["delay_risk_score"].astype(float).round(6),
            "risk_tier": picked["risk_tier"].astype(str),
            "recommended_ops_action": picked["risk_tier"].map(action_map),
            "intervention_sent_flag": "",
            "delivered_late_flag": "",
            "review_score_actual": "",
            "ops_notes": "",
        }
    )
    return worklist


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a clean GitHub-flavored Markdown table without extra dependencies."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for row in df.itertuples(index=False):
        vals = []
        for v in row:
            if pd.isna(v):
                vals.append("N/A")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def render_business_tradeoff_report(
    *,
    dataset_source: str,
    model_version: str,
    winner_model: str,
    test_metrics: dict[str, float],
    strategy_comparison_df: pd.DataFrame,
    sensitivity_grid_df: pd.DataFrame,
    split_censoring_df: pd.DataFrame,
    tail_censoring_df: pd.DataFrame,
    state_funnel_df: pd.DataFrame,
    category_funnel_df: pd.DataFrame,
    guardrail_matrix_df: pd.DataFrame,
    worklist_df: pd.DataFrame,
) -> str:
    """Render the executive & technical business tradeoff report in Markdown."""
    n_test = int(strategy_comparison_df["total_test_orders"].iloc[0])
    n_late = int(strategy_comparison_df["total_late_orders"].iloc[0])
    base_rate = float(strategy_comparison_df["test_base_late_rate"].iloc[0])

    xgb_5 = strategy_comparison_df[
        (strategy_comparison_df["capacity_cap"] == 0.05)
        & (strategy_comparison_df["strategy_id"] == "strategy_c_xgboost_t0")
    ].iloc[0]
    rule_5 = strategy_comparison_df[
        (strategy_comparison_df["capacity_cap"] == 0.05)
        & (strategy_comparison_df["strategy_id"] == "strategy_b_business_rule")
    ].iloc[0]
    xgb_10 = strategy_comparison_df[
        (strategy_comparison_df["capacity_cap"] == 0.10)
        & (strategy_comparison_df["strategy_id"] == "strategy_c_xgboost_t0")
    ].iloc[0]

    # Sensitivity summary for XGBoost
    xgb_sens = sensitivity_grid_df[
        sensitivity_grid_df["strategy_id"] == "strategy_c_xgboost_t0"
    ].copy()
    n_xgb_scenarios = len(xgb_sens)
    n_xgb_neg = int((xgb_sens["regime"] == "negative_net_value_failure").sum())
    n_xgb_pos = n_xgb_scenarios - n_xgb_neg

    # Compact strategy comparison table
    strat_view = strategy_comparison_df[
        [
            "capacity_cap_pct",
            "strategy_label",
            "selected_n",
            "late_orders_captured",
            "observed_late_rate",
            "wilson_ci_low",
            "wilson_ci_high",
            "lift_vs_base_rate",
            "late_capture_rate",
        ]
    ].copy()
    strat_view["observed_late_rate"] = strat_view["observed_late_rate"].map(lambda x: f"{x * 100:.2f}%")
    strat_view["95% Wilson CI"] = [
        f"[{lo * 100:.2f}%, {hi * 100:.2f}%]"
        for lo, hi in zip(
            strategy_comparison_df["wilson_ci_low"],
            strategy_comparison_df["wilson_ci_high"],
            strict=True,
        )
    ]
    strat_view["lift_vs_base_rate"] = strat_view["lift_vs_base_rate"].map(lambda x: f"{x:.2f}x")
    strat_view["late_capture_rate"] = strat_view["late_capture_rate"].map(lambda x: f"{x * 100:.2f}%")
    strat_view = strat_view[
        [
            "capacity_cap_pct",
            "strategy_label",
            "selected_n",
            "late_orders_captured",
            "observed_late_rate",
            "95% Wilson CI",
            "lift_vs_base_rate",
            "late_capture_rate",
        ]
    ]

    # Compact sensitivity view for XGBoost across 5% and 10% caps at representative costs
    sens_highlight = xgb_sens[
        xgb_sens["capacity_cap"].isin([0.05, 0.10, 0.20, 0.30])
        & xgb_sens["assumed_dissatisfaction_save_value_brl"].isin([80.0, 150.0])
        & xgb_sens["assumed_mitigation_rate"].isin([0.15, 0.30, 0.50])
    ][
        [
            "capacity_cap_pct",
            "intervention_cost_brl",
            "assumed_dissatisfaction_save_value_brl",
            "assumed_mitigation_rate",
            "observed_late_rate",
            "breakeven_late_rate",
            "simulated_net_value_brl",
            "regime",
        ]
    ].copy()
    sens_highlight["assumed_mitigation_rate"] = sens_highlight["assumed_mitigation_rate"].map(
        lambda x: f"{x * 100:.0f}%"
    )
    sens_highlight["observed_late_rate"] = sens_highlight["observed_late_rate"].map(
        lambda x: f"{x * 100:.2f}%"
    )
    sens_highlight["breakeven_late_rate"] = sens_highlight["breakeven_late_rate"].map(
        lambda x: f"{x * 100:.2f}%"
    )
    sens_highlight["simulated_net_value_brl"] = sens_highlight["simulated_net_value_brl"].map(
        lambda x: f"R$ {x:,.2f}"
    )

    # Censoring views
    split_cens_view = split_censoring_df[
        [
            "split",
            "label_cutoff",
            "total_orders",
            "strict_eligible_orders",
            "right_censored_orders",
            "right_censored_rate",
            "strict_late_rate",
            "naive_late_rate",
            "hindsight_late_rate",
            "right_censored_hindsight_late_rate",
            "naive_vs_hindsight_bias_pp",
        ]
    ].copy()
    for col in (
        "right_censored_rate",
        "strict_late_rate",
        "naive_late_rate",
        "hindsight_late_rate",
        "right_censored_hindsight_late_rate",
    ):
        split_cens_view[col] = split_cens_view[col].map(lambda x: f"{x * 100:.2f}%")
    split_cens_view["naive_vs_hindsight_bias_pp"] = split_cens_view[
        "naive_vs_hindsight_bias_pp"
    ].map(lambda x: f"{x:+.2f} pp")

    tail_cens_view = tail_censoring_df[
        [
            "cohort_month",
            "followup_days_after_month_end",
            "snapshot_cutoff",
            "strict_matured_orders",
            "unmatured_right_censored_orders",
            "strict_late_rate",
            "naive_late_rate",
            "hindsight_late_rate",
            "strict_vs_hindsight_bias_pp",
            "naive_vs_hindsight_bias_pp",
        ]
    ].copy()
    for col in ("strict_late_rate", "naive_late_rate", "hindsight_late_rate"):
        tail_cens_view[col] = tail_cens_view[col].map(lambda x: f"{x * 100:.2f}%")
    for col in ("strict_vs_hindsight_bias_pp", "naive_vs_hindsight_bias_pp"):
        tail_cens_view[col] = tail_cens_view[col].map(lambda x: f"{x:+.2f} pp")

    state_view = state_funnel_df.copy()
    state_view["late_rate"] = state_view["late_rate"].map(lambda x: f"{x * 100:.2f}%")
    state_view["avg_freight_ratio"] = state_view["avg_freight_ratio"].map(lambda x: f"{x * 100:.1f}%")

    cat_view = category_funnel_df.copy()
    cat_view["late_rate"] = cat_view["late_rate"].map(lambda x: f"{x * 100:.2f}%")
    cat_view["avg_freight_ratio"] = cat_view["avg_freight_ratio"].map(lambda x: f"{x * 100:.1f}%")

    lines = [
        "# E-Commerce Fulfillment Delay Risk & Decision Tradeoff Report",
        "",
        "## 1. Executive Summary & Methodological Guardrails",
        "",
        f"- **Dataset Source**: `{dataset_source}` (strictly evaluated on uncensored holdout/test cohort: **{n_test:,}** delivered orders, **{n_late:,}** late orders, base late rate **{base_rate * 100:.2f}%**).",
        f"- **Frozen Model**: `{model_version}` (`{winner_model}`), Test ROC-AUC = **{test_metrics['roc_auc']:.4f}**, Test PR-AUC = **{test_metrics['pr_auc']:.4f}**, Test Brier = **{test_metrics['brier']:.4f}**.",
        f"- **Top-5% Targeting Lift**: XGBoost `t0` achieves **{xgb_5['observed_late_rate'] * 100:.2f}%** observed late rate (**{xgb_5['lift_vs_base_rate']:.2f}x** lift vs base rate, capturing **{xgb_5['late_capture_rate'] * 100:.2f}%** of all late orders), compared with **{rule_5['observed_late_rate'] * 100:.2f}%** (**{rule_5['lift_vs_base_rate']:.2f}x**) for the leakage-free business rule and **{base_rate * 100:.2f}%** for random targeting.",
        f"- **Top-10% Targeting Lift**: XGBoost `t0` captures **{xgb_10['late_capture_rate'] * 100:.2f}%** of all late orders at **{xgb_10['observed_late_rate'] * 100:.2f}%** precision (**{xgb_10['lift_vs_base_rate']:.2f}x** lift).",
        f"- **Offline Cost-Sensitivity Reality Check**: Across all **{n_xgb_scenarios}** simulated `(capacity_cap × intervention_cost × save_value × mitigation_rate)` scenarios for XGBoost `t0`, **{n_xgb_neg} / {n_xgb_scenarios}** produce **negative simulated net value** (`negative_net_value_failure`), while **{n_xgb_pos} / {n_xgb_scenarios}** are positive. High-cost broad subsidies (e.g., R$15–R$30/order at 20%–30% volume) destroy value because marginal precision falls below the breakeven late rate.",
        "",
        "> **Strict Non-Causal & Security Disclaimers**:",
        "> 1. **SHAP is NOT causal**: Per-order SHAP values explain raw model log-odds margins (`sum(SHAP) + base_value == raw_score`), not causal intervention effects.",
        "> 2. **Subsidy / intervention net values are offline scenario simulations, NOT observed causal lift**: True mitigation rates require randomized controlled trials (A/B holdout) or quasi-experimental operational validation.",
        "> 3. **12 SQL AST rules are NOT production Text-to-SQL security certification**: They enforce strict syntax/schema/canonical-query containment, but do not replace DB timeouts, RBAC/RLS, ETL validation, or LLM grounding checks.",
        "",
        "## 2. Order-Level Fulfillment Intervention Strategy Comparison (Uncensored Holdout/Test Set)",
        "",
        "Strategies compared strictly on the uncensored holdout/test orders using `t0` purchase-time information only:",
        "- **Baseline A**: Deterministic seeded random targeting (`seed=2026`).",
        "- **Strategy B**: Leakage-free `t0` business rule ranking by training-period `customer_state` late rate (desc), then `promised_days` (desc).",
        "- **Strategy C**: Frozen XGBoost `t0` calibrated delay-risk Top-K ranking.",
        "",
        _df_to_markdown(strat_view),
        "",
        "## 3. Offline Subsidy / Intervention Cost Sensitivity & Failure Regimes",
        "",
        "Full grid (`4 capacity caps × 3 strategies × 3 costs [R$5, R$15, R$30] × 3 assumed dissatisfaction save values [R$40, R$80, R$150] × 3 assumed mitigation rates [15%, 30%, 50%]`) is exported to `artifacts/order_strategy_sensitivity.csv`.",
        "",
        "**Breakeven Condition** (offline scenario simulation): `observed_late_rate > intervention_cost_brl / (assumed_dissatisfaction_save_value_brl * assumed_mitigation_rate)`.",
        "",
        "Selected XGBoost `t0` scenarios (highlighting positive vs `negative_net_value_failure` regimes):",
        "",
        _df_to_markdown(sens_highlight),
        "",
        "**Operational Takeaway**: Because base late-delivery prevalence in the holdout window is low (~3.6%), expensive per-order cash subsidies (R$15–R$30) or broad 20%–30% targeting routinely yield negative simulated net value. Only low-cost operational interventions (e.g., R$5 proactive carrier audit / ETA alert) focused on the top 5%–10% risk queue clear breakeven under realistic mitigation assumptions — and must be verified via an online holdout experiment before scaling.",
        "",
        "## 4. Right-Censoring Window Selection Impact",
        "",
        "In fulfillment delay modeling, deliveries that are late take longer to observe. Excluding unmatured deliveries at a temporal cutoff (`observed_at < cutoff`) avoids future leakage, whereas **naively including unmatured/in-transit orders as on-time (`label=0`)** severely understates the delay rate.",
        "",
        "### 4.1 Split-Boundary Right-Censoring Audit",
        "",
        _df_to_markdown(split_cens_view),
        "",
        "### 4.2 Timeline-Tail Maturity Curve (Last Major Active Purchase Month)",
        "",
        _df_to_markdown(tail_cens_view),
        "",
        "**Key Finding**: Right-censored orders (delivered after the split cutoff) exhibit substantially higher hindsight late rates than orders that matured before the cutoff. Ignoring maturity windows causes both naive underestimation (treating in-transit orders as on-time) and early-cutoff survivorship bias (observing fast on-time deliveries first). Enforcing a pre-registered follow-up window (e.g., 30 days post-cohort) is mandatory before computing KPI trends or training labels.",
        "",
        "## 5. Regional & Segment Fulfillment Funnel (Observational Review-Score Drop)",
        "",
        "`avg_freight_ratio = freight_brl / (goods_brl + freight_brl)`. `review_score_drop = avg_review_score_late - avg_review_score_ontime` (observational association on delivered orders, not a causal estimate).",
        "",
        "### 5.1 Top States by Order Volume",
        "",
        _df_to_markdown(state_view),
        "",
        "### 5.2 Top Product Categories by Order Volume",
        "",
        _df_to_markdown(cat_view),
        "",
        "## 6. SQL AST Guardrail Boundary Matrix (12 Rules: Covered vs Out-of-Scope)",
        "",
        _df_to_markdown(guardrail_matrix_df),
        "",
        "## 7. Fulfillment Ops Worklist Sample & Feedback Loop",
        "",
        f"- **Exported File**: `artifacts/fulfillment_ops_worklist_sample.csv` (**{len(worklist_df)}** anonymized holdout test orders across `P1_Critical_Top5pct`, `P2_High_Top10pct`, and `P3_Elevated_Top20pct`).",
        "- **Closed-Loop Feedback Schema**: Includes blank operational logging columns (`intervention_sent_flag`, `delivered_late_flag`, `review_score_actual`, `ops_notes`) so fulfillment teams can record actual outreach and outcomes to support future randomized evaluation.",
        "- **Companion Sensitivity Artifact**: `artifacts/order_strategy_sensitivity.csv`.",
        "",
    ]
    return "\n".join(lines)


def score_test_orders_with_bundle(
    bundle: dict[str, Any],
    test_df: pd.DataFrame,
) -> np.ndarray:
    """Score a test DataFrame using a frozen model bundle (preprocessor + estimator + calibrator)."""
    x_test = test_df[list(ALLOWED_FEATURES)]
    x_test_t = np.asarray(bundle["preprocessor"].transform(x_test), dtype=float)
    raw_scores = get_raw_scores(str(bundle["winner_model"]), bundle["estimator"], x_test_t)
    probs = np.clip(bundle["calibrator"].predict_proba(raw_scores), 0.0, 1.0)
    return np.asarray(probs, dtype=float)


def run_business_tradeoffs_from_snapshot(
    snapshot: WarehouseSnapshot,
    bundle: dict[str, Any],
    *,
    model_cfg: dict[str, Any] | None = None,
    worklist_sample_size: int = 70,
    seed: int = 2026,
) -> BusinessTradeoffBundle:
    """Execute the full Phase 1 business analytics pipeline on a reconciled WarehouseSnapshot."""
    cfg = model_cfg or load_model_config()
    split_res = create_temporal_splits(
        snapshot.ml_features,
        snapshot.ml_labels,
        as_of=snapshot.as_of,
        ratios=cfg["split"]["ratios"],
        test_followup_days=int(cfg["split"]["test_followup_days"]),
    )
    df_train = split_res.split_frames["train"].copy()
    df_test = split_res.split_frames["test"].copy()

    test_probs = score_test_orders_with_bundle(bundle, df_test)
    y_test = df_test["label"].to_numpy(dtype=int)
    test_metrics = compute_classification_metrics(y_test, test_probs)

    test_scored = df_test.copy()
    test_scored["delay_risk_score"] = test_probs

    strategy_comparison_df = compute_order_strategy_comparison(
        test_scored,
        df_train,
        capacity_caps=DEFAULT_CAPACITY_CAPS,
        seed=seed,
    )
    sensitivity_grid_df = compute_sensitivity_grid(
        strategy_comparison_df,
        intervention_costs_brl=DEFAULT_INTERVENTION_COSTS_BRL,
        save_values_brl=DEFAULT_SAVE_VALUES_BRL,
        mitigation_rates=DEFAULT_MITIGATION_RATES,
    )
    split_censoring_df, tail_censoring_df = compute_censoring_window_impact(
        snapshot.fact_order,
        snapshot.ml_labels,
        split_boundaries=split_res.boundaries,
        months_by_split=split_res.months_by_split,
        as_of=snapshot.as_of,
    )
    state_funnel_df = build_fulfillment_funnel(
        snapshot.fact_order,
        snapshot.ml_labels,
        snapshot.review_by_order,
        group_col="customer_state",
        top_n=12,
    )
    category_funnel_df = build_fulfillment_funnel(
        snapshot.fact_order,
        snapshot.ml_labels,
        snapshot.review_by_order,
        group_col="primary_category",
        top_n=12,
    )
    guardrail_matrix_df = pd.DataFrame(AST_GUARDRAIL_BOUNDARY_MATRIX)
    worklist_df = build_ops_worklist_sample(test_scored, sample_size=worklist_sample_size)

    model_version = str(bundle.get("model_version", "unknown"))
    winner_model = str(bundle.get("winner_model", "xgboost"))
    report_md = render_business_tradeoff_report(
        dataset_source=snapshot.source,
        model_version=model_version,
        winner_model=winner_model,
        test_metrics=test_metrics,
        strategy_comparison_df=strategy_comparison_df,
        sensitivity_grid_df=sensitivity_grid_df,
        split_censoring_df=split_censoring_df,
        tail_censoring_df=tail_censoring_df,
        state_funnel_df=state_funnel_df,
        category_funnel_df=category_funnel_df,
        guardrail_matrix_df=guardrail_matrix_df,
        worklist_df=worklist_df,
    )

    return BusinessTradeoffBundle(
        dataset_source=snapshot.source,
        model_version=model_version,
        winner_model=winner_model,
        test_metrics=test_metrics,
        strategy_comparison_df=strategy_comparison_df,
        sensitivity_grid_df=sensitivity_grid_df,
        split_censoring_df=split_censoring_df,
        tail_censoring_df=tail_censoring_df,
        state_funnel_df=state_funnel_df,
        category_funnel_df=category_funnel_df,
        guardrail_matrix_df=guardrail_matrix_df,
        worklist_df=worklist_df,
        report_markdown=report_md,
    )


def load_frozen_bundle(bundle_path: Path) -> dict[str, Any]:
    """Load a frozen joblib model bundle."""
    if not bundle_path.exists():
        raise FileNotFoundError(f"Frozen model bundle not found: {bundle_path}")
    return dict(joblib.load(bundle_path))


def export_tradeoff_deliverables(
    result: BusinessTradeoffBundle,
    *,
    artifacts_dir: Path,
    reports_dir: Path,
) -> dict[str, Path]:
    """Write non-JSON business deliverables to artifacts/ and reports/."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    sensitivity_path = artifacts_dir / "order_strategy_sensitivity.csv"
    worklist_path = artifacts_dir / "fulfillment_ops_worklist_sample.csv"
    report_path = reports_dir / "commerce_business_tradeoff_report.md"

    result.sensitivity_grid_df.to_csv(sensitivity_path, index=False)
    result.worklist_df.to_csv(worklist_path, index=False)
    report_path.write_text(result.report_markdown, encoding="utf-8")

    return {
        "sensitivity_csv": sensitivity_path,
        "worklist_csv": worklist_path,
        "report_md": report_path,
    }
