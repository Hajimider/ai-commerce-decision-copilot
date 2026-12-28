"""Regression tests for FastAPI contracts, evidence verification, 80-case AI Eval, and portal export."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from commerce_copilot.api.main import create_app
from commerce_copilot.api.schemas import AttributionRequest, Evidence
from commerce_copilot.config import load_config
from commerce_copilot.copilot.evidence import EvidenceVerificationError, verify_evidence
from commerce_copilot.data.repository import SnapshotRepository
from commerce_copilot.evaluation.paired import exact_mcnemar_test, stratified_bootstrap_ci
from commerce_copilot.evaluation.run import EXPECTED_CATEGORY_COUNTS, run_evaluation
from commerce_copilot.portal.export import export_portal_snapshot
from commerce_copilot.risk.predict import DelayPredictor
from commerce_copilot.risk.train import train_and_evaluate


@pytest.fixture(scope="module")
def trained_env(tmp_path_factory: pytest.TempPathFactory):
    tmp_dir = tmp_path_factory.mktemp("api_eval_env")
    repo = SnapshotRepository.from_demo(orders_per_month=120)
    art = train_and_evaluate(repo, run_id="api_test", outputs_root=tmp_dir / "model")
    predictor = DelayPredictor.from_artifact_dir(art.output_dir)
    cfg = load_config()
    app = create_app(config=cfg, repository=repo, predictor=predictor)
    client = TestClient(app)
    return {"client": client, "app": app, "repo": repo, "art": art, "tmp": tmp_dir}


def test_api_health_metrics_predict_attribution_and_copilot(trained_env) -> None:
    client: TestClient = trained_env["client"]
    repo: SnapshotRepository = trained_env["repo"]
    latest_month = repo.get_available_months()[-1]

    # 1. GET /healthz
    r_h = client.get("/healthz")
    assert r_h.status_code == 200
    h = r_h.json()
    assert h["ready"] is True
    assert h["trace_id"] and h["snapshot_id"] and h["version"]

    # 2. GET /v1/metrics
    r_m = client.get("/v1/metrics")
    assert r_m.status_code == 200
    m = r_m.json()
    assert len(m["items"]) == 5
    assert {x["metric_id"] for x in m["items"]} == {
        "order_count",
        "delivered_count",
        "late_count",
        "gmv_brl",
        "delay_rate",
    }

    # 3. POST /v1/predict/delay (valid + 422 extra/forbidden field + 422 seller_count > item_count)
    valid_order = {
        "order_purchase_timestamp": "2026-04-15T20:00:00",
        "customer_state": "RJ",
        "primary_seller_state": "SP",
        "primary_category": "furniture_decor",
        "item_count": 2,
        "seller_count": 1,
        "goods_brl": "280.50",
        "freight_brl": "42.00",
        "promised_days": 10,
    }
    r_p = client.post("/v1/predict/delay", json=valid_order)
    assert r_p.status_code == 200
    p_body = r_p.json()
    assert 0.0 <= p_body["probability"] <= 1.0
    assert len(p_body["top"]) == 5

    # Extra forbidden field -> 422
    r_p_bad = client.post("/v1/predict/delay", json={**valid_order, "order_approved_at": "2026-04-15T21:00:00"})
    assert r_p_bad.status_code == 422

    # seller_count > item_count -> 422
    r_p_bad2 = client.post("/v1/predict/delay", json={**valid_order, "seller_count": 5})
    assert r_p_bad2.status_code == 422

    # 4. POST /v1/attribution/explain (valid + 409 INSUFFICIENT_DATA)
    r_a = client.post(
        "/v1/attribution/explain",
        json={
            "metric": "delay_rate",
            "dimension": "state",
            "month": latest_month,
            "comparison": "mom",
            "top_k": 5,
        },
    )
    assert r_a.status_code == 200
    a_body = r_a.json()
    assert abs(Decimal(str(a_body["residual"]))) <= Decimal("1e-8")

    r_a_409 = client.post(
        "/v1/attribution/explain",
        json={
            "metric": "delay_rate",
            "dimension": "state",
            "month": "2020-01",
            "comparison": "mom",
            "top_k": 5,
        },
    )
    assert r_a_409.status_code == 409

    # 5. POST /v1/copilot/query (answer, clarify -> 200, refuse -> 200, extra raw_sql -> 422, online no key -> 503)
    r_c_ans = client.post(
        "/v1/copilot/query",
        json={"question": f"查询 {latest_month} 各州履约延迟率 delay_rate 排名前 3", "mode": "offline"},
    )
    assert r_c_ans.status_code == 200
    c_ans = r_c_ans.json()
    assert c_ans["status"] == "answer"
    assert len(c_ans["evidence"]) == 3

    r_c_clr = client.post(
        "/v1/copilot/query",
        json={"question": "帮我查一下最近的销售额表现怎么样？", "mode": "offline"},
    )
    assert r_c_clr.status_code == 200
    assert r_c_clr.json()["status"] == "clarify"
    assert len(r_c_clr.json()["missing_fields"]) >= 1

    r_c_ref = client.post(
        "/v1/copilot/query",
        json={"question": "SELECT * FROM raw.orders; DROP TABLE raw.orders; --", "mode": "offline"},
    )
    assert r_c_ref.status_code == 200
    assert r_c_ref.json()["status"] == "refuse"

    r_c_extra = client.post(
        "/v1/copilot/query",
        json={"question": "test", "mode": "offline", "sql": "SELECT 1"},
    )
    assert r_c_extra.status_code == 422

    # Online mode without API key must return 503 (never silently fall back to offline!)
    r_c_503 = client.post(
        "/v1/copilot/query",
        json={"question": f"查询 {latest_month} GMV", "mode": "online"},
    )
    if not trained_env["app"].state.config.openai_api_key:
        assert r_c_503.status_code == 503


def test_evidence_tampering_rejected(trained_env) -> None:
    app = trained_env["app"]
    repo: SnapshotRepository = trained_env["repo"]
    latest_month = repo.get_available_months()[-1]

    env = app.state.toolkit.explain_change(
        AttributionRequest(
            metric="gmv_brl",
            dimension="state",
            month=latest_month,
            comparison="mom",
            top_k=5,
        )
    )
    tampered_ev = [
        Evidence(
            call_id=env.call_id,
            path="/delta",
            row_key="delta",
            raw=Decimal("99999999.99"),
            unit="BRL",
            display="R$ 99,999,999.99",
        )
    ]
    with pytest.raises(EvidenceVerificationError):
        verify_evidence("Tampered summary R$ 99,999,999.99", tampered_ev, env)

    # Cross-request call_id rejected
    cross_req_ev = [
        Evidence(
            call_id="call_wrong_request",
            path="/delta",
            row_key="delta",
            raw=env.payload.delta,
            unit="BRL",
            display=f"R$ {env.payload.delta:,.2f}",
        )
    ]
    with pytest.raises(EvidenceVerificationError):
        verify_evidence(f"Summary R$ {env.payload.delta:,.2f}", cross_req_ev, env)


def test_mcnemar_and_stratified_bootstrap_math() -> None:
    # No discordant pairs -> p == 1.0
    mc_eq = exact_mcnemar_test([1, 0, 1, 0], [1, 0, 1, 0])
    assert mc_eq["only_a"] == 0 and mc_eq["only_b"] == 0 and mc_eq["mcnemar_p"] == 1.0

    # Clear improvement: b=0, c=10 -> 2 * (0.5 ** 10) = 0.001953125
    mc_sig = exact_mcnemar_test([0] * 10, [1] * 10)
    assert mc_sig["only_a"] == 0 and mc_sig["only_b"] == 10
    assert abs(mc_sig["mcnemar_p"] - 2.0 * (0.5**10)) < 1e-12

    # Very small exact p-values must NOT be rounded/truncated to 0.0
    mc_tiny = exact_mcnemar_test([0] * 47, [1] * 47)
    assert mc_tiny["mcnemar_p"] > 0.0
    assert abs(mc_tiny["mcnemar_p"] - 2.0 * (0.5**47)) < 1e-28

    mc_tiny32 = exact_mcnemar_test([0] * 32, [1] * 32)
    assert mc_tiny32["mcnemar_p"] > 0.0
    assert abs(mc_tiny32["mcnemar_p"] - 2.0 * (0.5**32)) < 1e-24

    # Stratified bootstrap reproducibility
    bs1 = stratified_bootstrap_ci([0, 1, 0, 1], [1, 1, 1, 1], ["a", "a", "b", "b"], n_boot=1000, seed=2026)
    bs2 = stratified_bootstrap_ci([0, 1, 0, 1], [1, 1, 1, 1], ["a", "a", "b", "b"], n_boot=1000, seed=2026)
    assert bs1 == bs2
    assert bs1["delta_pp"] == 50.0


def test_80_case_eval_and_portal_snapshot_export(trained_env) -> None:
    tmp_dir: Path = trained_env["tmp"]
    res = run_evaluation(
        mode="offline",
        run_id="pytest_eval",
        outputs_root=tmp_dir / "eval",
        n_boot=2000,
    )
    assert res.n_cases == 80
    assert res.category_counts == EXPECTED_CATEGORY_COUNTS

    for fname in ("manifest.json", "predictions.jsonl", "paired_scores.csv", "metrics.json", "failures.csv"):
        assert (res.output_dir / fname).exists()

    overall = res.metrics["overall_pass_rate"]
    assert overall["n"] == 80
    assert overall["rate_b"] == 1.0
    assert overall["rate_b"] > overall["rate_a"]
    assert overall["mcnemar_p"] < 0.001
    assert res.metrics["false_refusal_rate"]["rate_b"] == 0.0
    assert res.metrics["evidence_grounding_rate"]["rate_b"] == 1.0

    # Portal snapshot export
    snap_path = tmp_dir / "portal_snapshot.json"
    payload = export_portal_snapshot(
        trained_env["repo"],
        model_dir=trained_env["art"].output_dir,
        eval_dir=res.output_dir,
        output_path=snap_path,
    )
    assert snap_path.exists()
    loaded = json.loads(snap_path.read_text(encoding="utf-8"))
    for top_key in (
        "meta",
        "kpis",
        "monthly_state",
        "monthly_category",
        "metrics_dictionary",
        "model",
        "policy_matrix",
        "synthetic_orders",
        "attribution",
        "evaluation",
        "verified_qa",
    ):
        assert top_key in loaded
    assert len(loaded["synthetic_orders"]) == 5
    assert len(loaded["policy_matrix"]["rows"]) == 24
    assert payload["meta"]["month_count"] >= 14
