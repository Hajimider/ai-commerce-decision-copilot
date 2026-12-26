"""Regression tests for purchase-time feature whitelist, temporal split, 3-model smoke, SHAP, and policy."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from commerce_copilot.data.repository import SnapshotRepository
from commerce_copilot.risk.features import (
    ALLOWED_FEATURES,
    FeatureLeakageError,
    extract_single_order_features,
    validate_feature_columns,
)
from commerce_copilot.risk.predict import DelayPredictor, PredictionSchemaError
from commerce_copilot.risk.split import SplitValidationError, create_temporal_splits
from commerce_copilot.risk.train import train_and_evaluate


def test_closed_feature_whitelist_rejects_forbidden_and_unknown_columns() -> None:
    assert validate_feature_columns(ALLOWED_FEATURES) == list(ALLOWED_FEATURES)

    # Reject forbidden post-purchase / label columns
    for forbidden in (
        "order_approved_at",
        "shipping_limit_date",
        "order_delivered_customer_date",
        "order_status",
        "review_score",
        "label",
        "observed_at",
    ):
        with pytest.raises(FeatureLeakageError):
            validate_feature_columns([*ALLOWED_FEATURES, forbidden])

    # Reject unlisted arbitrary column
    with pytest.raises(FeatureLeakageError):
        validate_feature_columns([*ALLOWED_FEATURES, "custom_unlisted_col"])

    # Reject missing whitelisted column
    with pytest.raises(FeatureLeakageError):
        validate_feature_columns(ALLOWED_FEATURES[:-1])


def test_online_payload_rejects_forbidden_fields() -> None:
    bad_payload = {
        "order_purchase_timestamp": "2026-04-10T12:00:00",
        "customer_state": "SP",
        "primary_seller_state": "SP",
        "primary_category": "health_beauty",
        "item_count": 1,
        "seller_count": 1,
        "goods_brl": 100.0,
        "freight_brl": 15.0,
        "promised_days": 10,
        "order_approved_at": "2026-04-10T13:00:00",
    }
    with pytest.raises(FeatureLeakageError):
        extract_single_order_features(bad_payload)


def test_temporal_split_ordering_zero_overlap_and_single_class_stop() -> None:
    repo = SnapshotRepository.from_demo(orders_per_month=120)
    feat_df, label_df = repo.get_training_frame()
    as_of = datetime.fromisoformat(repo.get_snapshot_meta()["as_of"])

    res = create_temporal_splits(feat_df, label_df, as_of=as_of)

    # Strict temporal ordering across splits
    t_train_max = res.split_frames["train"]["order_purchase_timestamp"].max()
    t_calib_min = res.split_frames["calib"]["order_purchase_timestamp"].min()
    t_calib_max = res.split_frames["calib"]["order_purchase_timestamp"].max()
    t_val_min = res.split_frames["val"]["order_purchase_timestamp"].min()
    t_val_max = res.split_frames["val"]["order_purchase_timestamp"].max()
    t_test_min = res.split_frames["test"]["order_purchase_timestamp"].min()

    assert t_train_max < t_calib_min
    assert t_calib_max < t_val_min
    assert t_val_max < t_test_min

    # Zero order_id overlap
    id_sets = [set(df["order_id"]) for df in res.split_frames.values()]
    assert sum(len(s) for s in id_sets) == len(set().union(*id_sets))

    # Diagnostics report right-censoring rate and positive rate
    for split_name in ("train", "calib", "val", "test"):
        diag = res.diagnostics[split_name]
        assert "right_censored_rate" in diag
        assert "positive_rate" in diag
        assert 0.0 < diag["positive_rate"] < 1.0

    # Hard stop if a split has only one class (never randomly resplits)
    single_class_labels = label_df.copy()
    single_class_labels.loc[single_class_labels["label"].notna(), "label"] = 0
    with pytest.raises(SplitValidationError, match="lacks both classes"):
        create_temporal_splits(feat_df, single_class_labels, as_of=as_of)


def test_three_model_smoke_calibration_shap_additivity_and_policy_grid(tmp_path: Path) -> None:
    repo = SnapshotRepository.from_demo(orders_per_month=150)
    art = train_and_evaluate(repo, run_id="test_smoke", outputs_root=tmp_path)

    # All 3 models evaluated on calib, val, test
    assert set(art.metrics_df["model"].unique()) == {"logistic_regression", "lightgbm", "xgboost"}
    assert set(art.metrics_df["split"].unique()) == {"calib", "val", "test"}

    # Contract artifacts written
    for fname in (
        "split.json",
        "feature_manifest.json",
        "metrics.csv",
        "calibration.csv",
        "shap_top.csv",
        "policy_matrix.csv",
        "model_bundle.joblib",
    ):
        assert (art.output_dir / fname).exists()

    # 10-bin calibration curve
    assert len(art.calibration_df) == 10

    # Policy sensitivity grid: 2 strategies x 4 r values x 3 cost values = 24 rows
    assert len(art.policy_matrix_df) == 24
    assert set(art.policy_matrix_df["strategy"]) == {"subsidy", "reroute"}
    assert set(art.policy_matrix_df["r"]) == {0.0, 0.1, 0.2, 0.3}
    assert set(art.policy_matrix_df["cost_brl"]) == {2.0, 5.0, 10.0}

    # Verify single-order prediction + exact SHAP additivity + version mismatch rejection
    predictor = DelayPredictor.from_artifact_dir(art.output_dir)
    sample_req = {
        "order_purchase_timestamp": "2026-04-15T20:30:00",
        "customer_state": "RJ",
        "primary_seller_state": "SP",
        "primary_category": "furniture_decor",
        "item_count": 2,
        "seller_count": 2,
        "goods_brl": 350.0,
        "freight_brl": 65.0,
        "promised_days": 8,
    }
    pred = predictor.predict_one(sample_req)
    assert 0.0 <= pred.probability <= 1.0
    assert len(pred.top) == 5
    assert pred.additivity_error <= 1e-4 * max(1.0, abs(pred.raw_score))

    with pytest.raises(PredictionSchemaError):
        predictor.predict_one(sample_req, expected_model_version="v0.0.0-wrong")
