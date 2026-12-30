"""Fast CI-safe unit tests for Phase 1 business tradeoffs, censoring audit, and deliverables."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from commerce_copilot.ops.business_tradeoffs import (
    AST_GUARDRAIL_BOUNDARY_MATRIX,
    build_fulfillment_funnel,
    build_ops_worklist_sample,
    compute_censoring_window_impact,
    compute_order_strategy_comparison,
    compute_sensitivity_grid,
    export_tradeoff_deliverables,
    render_business_tradeoff_report,
    wilson_ci,
)


def _make_synthetic_scored_frames(n_train: int = 500, n_test: int = 400) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(2026)
    states = np.array(["SP", "RJ", "AL", "BA", "MG"])
    state_probs = {"SP": 0.02, "MG": 0.03, "RJ": 0.08, "BA": 0.14, "AL": 0.30}
    categories = np.array(["bed_bath_table", "health_beauty", "electronics", "watches_gifts"])

    def _build(n: int, prefix: str, start_date: str) -> pd.DataFrame:
        st = rng.choice(states, size=n, p=[0.45, 0.20, 0.10, 0.10, 0.15])
        promised = rng.integers(8, 35, size=n)
        base_p = np.array([state_probs[s] for s in st]) + np.where(promised >= 26, 0.12, 0.0)
        base_p = np.clip(base_p, 0.01, 0.85)
        labels = (rng.random(n) < base_p).astype(int)
        # Model score carries clear discriminative signal for unit-test ranking check
        scores = np.clip(0.55 * base_p + 0.35 * labels + rng.normal(0.0, 0.05, size=n), 0.001, 0.999)
        dates = pd.date_range(start_date, periods=n, freq="2h")
        return pd.DataFrame(
            {
                "order_id": [f"{prefix}_{i:05d}" for i in range(n)],
                "order_purchase_timestamp": dates,
                "customer_state": st,
                "primary_seller_state": rng.choice(["SP", "MG", "PR"], size=n),
                "primary_category": rng.choice(categories, size=n),
                "promised_days": promised,
                "goods_brl": np.round(rng.uniform(40.0, 350.0, size=n), 2),
                "freight_brl": np.round(rng.uniform(10.0, 60.0, size=n), 2),
                "label": labels,
                "delay_risk_score": scores,
            }
        )

    return _build(n_train, "TR", "2017-06-01"), _build(n_test, "TE", "2018-06-01")


def test_wilson_ci_bounds_and_edge_cases() -> None:
    lo, hi = wilson_ci(10, 100)
    assert 0.0 < lo < 0.10 < hi < 0.20
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo0, hi0 = wilson_ci(0, 50)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.10


def test_strategy_comparison_and_sensitivity_failure_regimes() -> None:
    train_df, test_df = _make_synthetic_scored_frames()
    comp = compute_order_strategy_comparison(test_df, train_df, seed=2026)

    assert len(comp) == 12  # 4 caps x 3 strategies
    assert set(comp["capacity_cap_pct"]) == {"5%", "10%", "20%", "30%"}
    assert ((comp["wilson_ci_low"] <= comp["observed_late_rate"]) & (comp["observed_late_rate"] <= comp["wilson_ci_high"])).all()

    xgb_10 = comp[(comp["capacity_cap_pct"] == "10%") & (comp["strategy_id"] == "strategy_c_xgboost_t0")].iloc[0]
    rand_10 = comp[(comp["capacity_cap_pct"] == "10%") & (comp["strategy_id"] == "baseline_a_random")].iloc[0]
    assert xgb_10["observed_late_rate"] > rand_10["observed_late_rate"]
    assert xgb_10["lift_vs_base_rate"] > 1.5

    sens = compute_sensitivity_grid(comp)
    assert len(sens) == 12 * 3 * 3 * 3  # 324 scenarios
    assert (sens["simulation_note"] == "offline_non_causal_scenario_simulation").all()
    assert "negative_net_value_failure" in set(sens["regime"])

    # Spot-check exact formula on first row
    row0 = sens.iloc[0]
    expected_mit = row0["late_orders_captured"] * row0["assumed_mitigation_rate"]
    expected_net = expected_mit * row0["assumed_dissatisfaction_save_value_brl"] - row0["selected_n"] * row0["intervention_cost_brl"]
    assert abs(row0["simulated_net_value_brl"] - round(expected_net, 2)) < 1e-6


def test_censoring_window_impact_quantifies_naive_bias() -> None:
    # Construct 100 orders in 2018-03: 70 on-time delivered before 2018-04-01, 30 late delivered in 2018-04
    n = 100
    purchase_ts = pd.to_datetime(["2018-03-10 10:00:00"] * n)
    observed_ts = pd.to_datetime(["2018-03-20 10:00:00"] * 70 + ["2018-04-12 10:00:00"] * 30)
    labels = [0] * 70 + [1] * 30

    fact_order = pd.DataFrame(
        {
            "order_id": [f"O{i:03d}" for i in range(n)],
            "order_status": ["delivered"] * n,
            "order_purchase_timestamp": purchase_ts,
        }
    )
    ml_labels = pd.DataFrame(
        {
            "order_id": [f"O{i:03d}" for i in range(n)],
            "label": pd.Series(labels, dtype="Int64"),
            "observed_at": observed_ts,
            "exclusion_reason": ["eligible"] * n,
        }
    )

    split_df, tail_df = compute_censoring_window_impact(
        fact_order,
        ml_labels,
        split_boundaries={
            "T1": "2018-03-01 00:00:00",
            "T2": "2018-04-01 00:00:00",
            "T3": "2018-05-01 00:00:00",
            "test_label_cutoff": "2018-06-01 00:00:00",
        },
        months_by_split={"train": [], "calib": ["2018-03"], "val": [], "test": []},
        as_of=datetime(2018, 6, 1, 0, 0, 0),
    )

    calib_row = split_df[split_df["split"] == "calib"].iloc[0]
    assert calib_row["right_censored_orders"] == 30
    assert calib_row["hindsight_late_rate"] == 0.3
    assert calib_row["naive_late_rate"] == 0.0
    assert calib_row["naive_vs_hindsight_bias_pp"] == -30.0
    assert calib_row["right_censored_hindsight_late_rate"] == 1.0
    assert len(tail_df) >= 2


def test_funnel_worklist_and_report_export_without_path_leaks(tmp_path: Path) -> None:
    train_df, test_df = _make_synthetic_scored_frames(n_train=200, n_test=120)
    comp = compute_order_strategy_comparison(test_df, train_df, seed=2026)
    sens = compute_sensitivity_grid(comp)

    fact_order = test_df[["order_id", "customer_state", "primary_category", "goods_brl", "freight_brl"]].copy()
    ml_labels = test_df[["order_id", "label"]].copy()
    # Late orders have systematically lower review scores
    review_by_order = pd.DataFrame(
        {
            "order_id": test_df["order_id"],
            "avg_review_score": np.where(test_df["label"] == 1, 2.0, 4.5),
        }
    )

    state_funnel = build_fulfillment_funnel(fact_order, ml_labels, review_by_order, group_col="customer_state")
    cat_funnel = build_fulfillment_funnel(fact_order, ml_labels, review_by_order, group_col="primary_category")
    assert (state_funnel["review_score_drop"].dropna() < 0).all()
    assert (cat_funnel["avg_freight_ratio"] > 0).all()

    worklist = build_ops_worklist_sample(test_df, sample_size=70)
    assert len(worklist) == 70
    assert worklist["order_ref"].str.startswith("ORD-").all()
    for blank_col in ("intervention_sent_flag", "delivered_late_flag", "review_score_actual", "ops_notes"):
        assert (worklist[blank_col] == "").all()

    # Minimal censoring frames for report rendering
    split_cens = pd.DataFrame(
        [
            {
                "split": "test",
                "label_cutoff": "2018-10-17",
                "total_orders": 120,
                "strict_eligible_orders": 120,
                "right_censored_orders": 0,
                "right_censored_rate": 0.0,
                "strict_late_rate": 0.05,
                "naive_late_rate": 0.05,
                "hindsight_late_rate": 0.05,
                "right_censored_hindsight_late_rate": 0.0,
                "naive_vs_hindsight_bias_pp": 0.0,
            }
        ]
    )
    tail_cens = pd.DataFrame(
        [
            {
                "cohort_month": "2018-08",
                "followup_days_after_month_end": 0,
                "snapshot_cutoff": "2018-09-01",
                "strict_matured_orders": 80,
                "unmatured_right_censored_orders": 40,
                "strict_late_rate": 0.02,
                "naive_late_rate": 0.013,
                "hindsight_late_rate": 0.05,
                "strict_vs_hindsight_bias_pp": -3.0,
                "naive_vs_hindsight_bias_pp": -3.7,
            }
        ]
    )
    guard_df = pd.DataFrame(AST_GUARDRAIL_BOUNDARY_MATRIX)

    report = render_business_tradeoff_report(
        dataset_source="synthetic_ci",
        model_version="v1.0.0-xgboost-ci",
        winner_model="xgboost",
        test_metrics={"roc_auc": 0.77, "pr_auc": 0.11, "brier": 0.035},
        strategy_comparison_df=comp,
        sensitivity_grid_df=sens,
        split_censoring_df=split_cens,
        tail_censoring_df=tail_cens,
        state_funnel_df=state_funnel,
        category_funnel_df=cat_funnel,
        guardrail_matrix_df=guard_df,
        worklist_df=worklist,
    )

    assert "SHAP is NOT causal" in report
    assert "offline scenario simulations, NOT observed causal lift" in report
    assert "12 SQL AST rules are NOT production Text-to-SQL security certification" in report
    assert "NOT COVERED BY AST RULES" in report
    # No local absolute paths leaked
    assert not re.search(r"[A-Za-z]:\\|/Users/|/home/", report)

    from commerce_copilot.ops.business_tradeoffs import BusinessTradeoffBundle

    bundle = BusinessTradeoffBundle(
        dataset_source="synthetic_ci",
        model_version="v1.0.0-xgboost-ci",
        winner_model="xgboost",
        test_metrics={"roc_auc": 0.77, "pr_auc": 0.11, "brier": 0.035},
        strategy_comparison_df=comp,
        sensitivity_grid_df=sens,
        split_censoring_df=split_cens,
        tail_censoring_df=tail_cens,
        state_funnel_df=state_funnel,
        category_funnel_df=cat_funnel,
        guardrail_matrix_df=guard_df,
        worklist_df=worklist,
        report_markdown=report,
    )
    out = export_tradeoff_deliverables(bundle, artifacts_dir=tmp_path / "artifacts", reports_dir=tmp_path / "reports")
    assert out["sensitivity_csv"].exists()
    assert out["worklist_csv"].exists()
    assert out["report_md"].exists()
