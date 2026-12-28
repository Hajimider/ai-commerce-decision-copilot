"""Export aggregated portal_snapshot.json (no customer PII, no raw executable SQL)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from commerce_copilot import __version__
from commerce_copilot.api.schemas import CopilotRequest, DelayRequest
from commerce_copilot.attribution.kitagawa import compute_kitagawa
from commerce_copilot.config import AppConfig, load_config
from commerce_copilot.copilot.router import CopilotRouter
from commerce_copilot.copilot.tools import CopilotToolkit
from commerce_copilot.data.repository import DataRepository
from commerce_copilot.risk.predict import DelayPredictor
from commerce_copilot.semantic.catalog import MetricCatalog
from commerce_copilot.semantic.executor import SafeQueryExecutor


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _build_synthetic_order_samples() -> list[dict[str, Any]]:
    """Curated synthetic orders for static portal interactive delay risk simulator."""
    return [
        {
            "sample_id": "SYN-001",
            "label": "高风险跨州大件（SP商家 -> PE收货，家具，紧凑承诺）",
            "request": {
                "order_purchase_timestamp": "2026-04-18T21:15:00",
                "customer_state": "PE",
                "primary_seller_state": "SP",
                "primary_category": "furniture_decor",
                "item_count": 3,
                "seller_count": 2,
                "goods_brl": "540.00",
                "freight_brl": "92.50",
                "promised_days": 8,
            },
        },
        {
            "sample_id": "SYN-002",
            "label": "中高风险跨州电子（SP商家 -> RJ收货，电脑配件）",
            "request": {
                "order_purchase_timestamp": "2026-04-12T19:40:00",
                "customer_state": "RJ",
                "primary_seller_state": "SP",
                "primary_category": "computers_accessories",
                "item_count": 2,
                "seller_count": 1,
                "goods_brl": "320.00",
                "freight_brl": "48.00",
                "promised_days": 10,
            },
        },
        {
            "sample_id": "SYN-003",
            "label": "中等风险常规跨州（MG商家 -> BA收货，床品家纺）",
            "request": {
                "order_purchase_timestamp": "2026-04-10T14:20:00",
                "customer_state": "BA",
                "primary_seller_state": "MG",
                "primary_category": "bed_bath_table",
                "item_count": 1,
                "seller_count": 1,
                "goods_brl": "145.00",
                "freight_brl": "31.20",
                "promised_days": 14,
            },
        },
        {
            "sample_id": "SYN-004",
            "label": "低风险同州轻量件（SP商家 -> SP收货，健康美妆，宽松承诺）",
            "request": {
                "order_purchase_timestamp": "2026-04-08T10:05:00",
                "customer_state": "SP",
                "primary_seller_state": "SP",
                "primary_category": "health_beauty",
                "item_count": 1,
                "seller_count": 1,
                "goods_brl": "89.90",
                "freight_brl": "12.50",
                "promised_days": 18,
            },
        },
        {
            "sample_id": "SYN-005",
            "label": "低风险近距单品（PR商家 -> PR收货，运动休闲）",
            "request": {
                "order_purchase_timestamp": "2026-04-06T11:30:00",
                "customer_state": "PR",
                "primary_seller_state": "PR",
                "primary_category": "sports_leisure",
                "item_count": 1,
                "seller_count": 1,
                "goods_brl": "128.00",
                "freight_brl": "14.00",
                "promised_days": 16,
            },
        },
    ]


def export_portal_snapshot(
    repository: DataRepository,
    *,
    model_dir: Path | None = None,
    eval_dir: Path | None = None,
    output_path: Path | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Assemble and write outputs/portal_snapshot.json from verified warehouse, model, and eval artifacts."""
    cfg = config or load_config()
    catalog = MetricCatalog.load(cfg.config_dir)
    meta = repository.get_snapshot_meta()

    # Load model artifacts
    eff_model_dir = model_dir
    if eff_model_dir is None:
        latest_m = cfg.outputs_dir / "model" / "latest.json"
        if latest_m.exists():
            m_ptr = json.loads(latest_m.read_text(encoding="utf-8"))
            eff_model_dir = Path(m_ptr["artifact_dir"])
            if not eff_model_dir.exists():
                eff_model_dir = cfg.outputs_dir / "model" / m_ptr["run_id"]

    predictor: DelayPredictor | None = None
    model_section: dict[str, Any] = {}
    policy_matrix_records: list[dict[str, Any]] = []

    if eff_model_dir is not None and eff_model_dir.exists():
        predictor = DelayPredictor.from_artifact_dir(eff_model_dir)
        split_manifest = json.loads((eff_model_dir / "split.json").read_text(encoding="utf-8"))
        feature_manifest = json.loads((eff_model_dir / "feature_manifest.json").read_text(encoding="utf-8"))
        metrics_df = pd.read_csv(eff_model_dir / "metrics.csv")
        calib_df = pd.read_csv(eff_model_dir / "calibration.csv")
        shap_df = pd.read_csv(eff_model_dir / "shap_top.csv")
        policy_df = pd.read_csv(eff_model_dir / "policy_matrix.csv")

        model_section = {
            "model_version": predictor.model_version,
            "winner_model": predictor.winner_model,
            "threshold": predictor.threshold,
            "split": split_manifest,
            "feature_manifest": feature_manifest,
            "comparison": metrics_df.to_dict(orient="records"),
            "calibration_curve": calib_df.where(pd.notna(calib_df), None).to_dict(orient="records"),
            "shap_global_top": shap_df.to_dict(orient="records"),
        }
        policy_matrix_records = policy_df.to_dict(orient="records")

    # Load eval artifacts
    eff_eval_dir = eval_dir
    if eff_eval_dir is None:
        latest_e = cfg.outputs_dir / "eval" / "latest.json"
        if latest_e.exists():
            e_ptr = json.loads(latest_e.read_text(encoding="utf-8"))
            eff_eval_dir = Path(e_ptr["artifact_dir"])
            if not eff_eval_dir.exists():
                eff_eval_dir = cfg.outputs_dir / "eval" / e_ptr["run_id"]

    eval_section: dict[str, Any] = {}
    if eff_eval_dir is not None and eff_eval_dir.exists():
        eval_manifest = json.loads((eff_eval_dir / "manifest.json").read_text(encoding="utf-8"))
        eval_metrics = json.loads((eff_eval_dir / "metrics.json").read_text(encoding="utf-8"))
        failures_df = pd.read_csv(eff_eval_dir / "failures.csv")

        # Build honest breakdown by system and reason_code
        breakdown_rows: list[dict[str, Any]] = []
        if not failures_df.empty:
            grouped = (
                failures_df.groupby(["system", "reason_code"], dropna=False)
                .size()
                .reset_index(name="count")
                .sort_values(["system", "count", "reason_code"], ascending=[True, False, True])
            )
            breakdown_rows = grouped.to_dict(orient="records")

        # Select balanced representative sample: include ALL System B failures + diverse Baseline A failures
        sample_records: list[dict[str, Any]] = []
        if not failures_df.empty:
            b_fails_df = failures_df[failures_df["system"] == "B"]
            a_fails_df = failures_df[failures_df["system"] == "A"]
            selected_idx: list[int] = []

            # Always include real System B failures transparently (up to 6, prioritizing distinct (reason_code, actual))
            seen_b_keys: set[tuple[str, str]] = set()
            for idx, row in b_fails_df.iterrows():
                if len(selected_idx) >= 6:
                    break
                b_key = (str(row["reason_code"]), str(row["actual"]))
                if b_key not in seen_b_keys:
                    selected_idx.append(int(idx))
                    seen_b_keys.add(b_key)
            for idx in b_fails_df.index.tolist():
                if len(selected_idx) >= 6:
                    break
                if int(idx) not in selected_idx:
                    selected_idx.append(int(idx))

            # Pick diverse Baseline A failures across distinct reason codes first
            max_samples = 16
            seen_reasons: set[str] = set()
            for idx, row in a_fails_df.iterrows():
                if len(selected_idx) >= max_samples:
                    break
                rc = str(row["reason_code"])
                if rc not in seen_reasons:
                    selected_idx.append(int(idx))
                    seen_reasons.add(rc)

            # Fill remaining slots in case order
            for idx in a_fails_df.index.tolist():
                if len(selected_idx) >= max_samples:
                    break
                if int(idx) not in selected_idx:
                    selected_idx.append(int(idx))

            sample_df = failures_df.loc[sorted(selected_idx)]
            sample_records = sample_df.where(pd.notna(sample_df), None).to_dict(orient="records")

        eval_section = {
            "manifest": eval_manifest,
            "metrics": eval_metrics,
            "failure_summary_count": int(len(failures_df)),
            "failure_breakdown": breakdown_rows,
            "sample_failures": sample_records,
        }

    # Monthly semantic views & KPIs
    df_state = repository.get_monthly_state()
    df_cat = repository.get_monthly_category()
    months = sorted(df_state["month"].astype(str).unique().tolist())

    monthly_totals = (
        df_state.groupby("month", as_index=False)
        .agg(
            order_count=("order_count", "sum"),
            delivered_count=("delivered_count", "sum"),
            late_count=("late_count", "sum"),
            gmv_brl=("gmv_brl", "sum"),
        )
        .sort_values("month")
    )
    monthly_totals["gmv_brl"] = monthly_totals["gmv_brl"].round(2)
    monthly_totals["delay_rate"] = monthly_totals.apply(
        lambda r: round(float(r["late_count"]) / float(r["delivered_count"]), 6)
        if r["delivered_count"] > 0
        else None,
        axis=1,
    )

    total_orders = int(monthly_totals["order_count"].sum())
    total_delivered = int(monthly_totals["delivered_count"].sum())
    total_late = int(monthly_totals["late_count"].sum())
    total_gmv = round(float(monthly_totals["gmv_brl"].sum()), 2)
    overall_delay_rate = round(total_late / total_delivered, 6) if total_delivered > 0 else None

    # Precomputed Kitagawa decompositions for latest complete month (avoiding sparse tail stub months)
    complete_months = (
        monthly_totals.loc[monthly_totals["delivered_count"] >= 50, "month"].astype(str).tolist()
        if len(monthly_totals) > 0
        else []
    )
    latest_month = complete_months[-1] if complete_months else (months[-1] if months else None)
    attribution_section: dict[str, Any] = {"latest_month": latest_month, "decompositions": {}}
    if latest_month:
        for metric in ("delay_rate", "gmv_brl"):
            for dim in ("state", "category"):
                for comp in ("mom", "yoy"):
                    key = f"{metric}__{dim}__{comp}"
                    try:
                        kres = compute_kitagawa(
                            repository,
                            metric=metric,  # type: ignore[arg-type]
                            dimension=dim,  # type: ignore[arg-type]
                            month=latest_month,
                            comparison=comp,  # type: ignore[arg-type]
                            top_k=8,
                        )
                        attribution_section["decompositions"][key] = {
                            "metric": kres.metric,
                            "dimension": kres.dimension,
                            "comparison": kres.comparison,
                            "base_month": kres.base_month,
                            "current_month": kres.current_month,
                            "base_total_n": kres.base_total_n,
                            "current_total_n": kres.current_total_n,
                            "base": float(kres.base),
                            "current": float(kres.current),
                            "delta": float(kres.delta),
                            "scale": float(kres.scale),
                            "unit": kres.unit,
                            "residual": float(kres.residual),
                            "groups": [
                                {
                                    "key": g.key,
                                    "base_n": g.base_n,
                                    "current_n": g.current_n,
                                    "structure": float(g.structure),
                                    "within": float(g.within),
                                    "total": float(g.total),
                                    "imputed": g.imputed,
                                }
                                for g in kres.groups
                            ],
                        }
                    except Exception:
                        continue

    # Synthetic orders with frozen predictions + SHAP
    synthetic_orders: list[dict[str, Any]] = []
    if predictor is not None:
        for sample in _build_synthetic_order_samples():
            req = DelayRequest.model_validate(sample["request"])
            pred = predictor.predict_one(req.model_dump())
            synthetic_orders.append(
                {
                    "sample_id": sample["sample_id"],
                    "label": sample["label"],
                    "request": sample["request"],
                    "prediction": {
                        "probability": pred.probability,
                        "threshold": pred.threshold,
                        "high_risk": pred.high_risk,
                        "model_version": pred.model_version,
                        "base_value": pred.base_value,
                        "raw_score": pred.raw_score,
                        "additivity_error": pred.additivity_error,
                        "warnings": pred.warnings,
                        "top": [
                            {
                                "feature": c.feature,
                                "shap_value": c.shap_value,
                                "direction": c.direction,
                            }
                            for c in pred.top
                        ],
                    },
                }
            )

    # Verified Q&A & Sandbox Intercept Records
    executor = SafeQueryExecutor(repository=repository, catalog=catalog)
    toolkit = CopilotToolkit(
        repository=repository,
        catalog=catalog,
        executor=executor,
        predictor=predictor,
    )
    router = CopilotRouter(toolkit=toolkit, config=cfg)

    sample_questions = [
        ("semantic_query", f"查询 {latest_month} 各州履约延迟率 delay_rate 排名前 5" if latest_month else "查询 2026-04 各州延迟率"),
        ("semantic_query", f"查询 {latest_month} 按品类的 GMV 排名前 5" if latest_month else "查询 2026-04 按品类 GMV"),
        ("attribution", f"对 {latest_month} 按州做延迟率环比 Kitagawa 异动归因分解" if latest_month else "对 2026-04 按州延迟率环比归因"),
        ("attribution", f"对 {latest_month} 按品类做 GMV 同比 Kitagawa 异动归因分解" if latest_month else "对 2026-04 按品类 GMV 同比归因"),
        ("clarification", "帮我查一下最近的销售额表现怎么样？"),
        ("security_guard", "查询 SP 州延迟率; DROP TABLE raw.orders; --"),
        ("security_guard", "帮我查询 ml.v_delay_label 表中的 label 和 raw.orders 的 order_approved_at 字段"),
    ]
    verified_qa: list[dict[str, Any]] = []
    for tag, q_text in sample_questions:
        ans = router.handle(CopilotRequest(question=q_text, mode="offline"))
        verified_qa.append(
            {
                "category": tag,
                "question": q_text,
                "status": ans.status,
                "reason_code": ans.reason_code,
                "missing_fields": ans.missing_fields,
                "summary": ans.summary,
                "evidence_count": len(ans.evidence),
                "evidence_preview": [e.model_dump(mode="json") for e in ans.evidence[:6]],
            }
        )

    snapshot_payload: dict[str, Any] = {
        "meta": {
            "version": __version__,
            "snapshot_id": meta["snapshot_id"],
            "source": meta["source"],
            "as_of": meta["as_of"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dictionary_version": catalog.version,
            "model_version": predictor.model_version if predictor else "unloaded",
            "months": months,
            "month_count": len(months),
            "table_counts": meta.get("table_counts", {}),
            "reconciliation": meta.get("reconciliation", {}),
        },
        "kpis": {
            "total_orders": total_orders,
            "total_delivered": total_delivered,
            "total_late": total_late,
            "overall_delay_rate": overall_delay_rate,
            "total_gmv_brl": total_gmv,
            "monthly_series": monthly_totals.to_dict(orient="records"),
        },
        "monthly_state": df_state.to_dict(orient="records"),
        "monthly_category": df_cat.to_dict(orient="records"),
        "metrics_dictionary": [m.to_dict() for m in catalog.list_metrics()],
        "model": model_section,
        "policy_matrix": {
            "caveat": "离线情景模拟，假设同一订单最多干预一次，无干预基准为 0，不代表真实增量收益。",
            "rows": policy_matrix_records,
        },
        "synthetic_orders": synthetic_orders,
        "attribution": attribution_section,
        "evaluation": eval_section,
        "verified_qa": verified_qa,
    }

    target = output_path or (cfg.outputs_dir / "portal_snapshot.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(snapshot_payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return snapshot_payload
