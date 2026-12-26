"""Three-model training, sigmoid calibration, validation selection, frozen test scoring, and export."""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from commerce_copilot.config import OUTPUTS_DIR, load_model_config
from commerce_copilot.data.repository import DataRepository
from commerce_copilot.risk.calibration import (
    SigmoidCalibrator,
    compute_calibration_curve_10bin,
    compute_classification_metrics,
    select_threshold_by_capacity,
)
from commerce_copilot.risk.explain import (
    compute_shap_explanations,
    get_raw_scores,
    summarize_global_shap,
)
from commerce_copilot.risk.features import (
    ALLOWED_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    validate_feature_columns,
)
from commerce_copilot.risk.policy import compute_policy_matrix
from commerce_copilot.risk.split import create_temporal_splits

MODEL_PRIORITY = {
    "logistic_regression": 0,
    "lightgbm": 1,
    "xgboost": 2,
}


@dataclass
class TrainingArtifacts:
    """Outputs of a frozen model training run."""

    run_id: str
    model_version: str
    winner_model: str
    threshold: float
    output_dir: Path
    split_manifest: dict[str, Any]
    feature_manifest: dict[str, Any]
    metrics_df: pd.DataFrame
    calibration_df: pd.DataFrame
    shap_top_df: pd.DataFrame
    policy_matrix_df: pd.DataFrame


def _build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, list(NUMERIC_FEATURES)),
            ("cat", categorical_pipe, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def _build_estimators(model_cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    params = model_cfg["models"]
    lr_p = params["logistic_regression"]
    lgb_p = params["lightgbm"]
    xgb_p = params["xgboost"]

    return {
        "logistic_regression": LogisticRegression(
            C=float(lr_p["C"]),
            max_iter=int(lr_p["max_iter"]),
            class_weight=lr_p.get("class_weight", "balanced"),
            random_state=seed,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=int(lgb_p["n_estimators"]),
            learning_rate=float(lgb_p["learning_rate"]),
            num_leaves=int(lgb_p["num_leaves"]),
            min_child_samples=int(lgb_p["min_child_samples"]),
            subsample=float(lgb_p["subsample"]),
            colsample_bytree=float(lgb_p["colsample_bytree"]),
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=int(xgb_p["n_estimators"]),
            learning_rate=float(xgb_p["learning_rate"]),
            max_depth=int(xgb_p["max_depth"]),
            min_child_weight=float(xgb_p["min_child_weight"]),
            subsample=float(xgb_p["subsample"]),
            colsample_bytree=float(xgb_p["colsample_bytree"]),
            reg_lambda=float(xgb_p["reg_lambda"]),
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        ),
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def train_and_evaluate(
    repository: DataRepository,
    *,
    run_id: str | None = None,
    outputs_root: Path | None = None,
    model_cfg: dict[str, Any] | None = None,
) -> TrainingArtifacts:
    """Execute leakage-proof temporal split, 3-model comparison, calibration, SHAP, and policy grid."""
    cfg = model_cfg or load_model_config()
    seed = int(cfg.get("seed", 2026))
    meta = repository.get_snapshot_meta()
    as_of = datetime.fromisoformat(str(meta["as_of"]))

    features_df, labels_df = repository.get_training_frame()
    feat_only_cols = [
        c for c in features_df.columns if c not in {"batch_id", "order_id", "order_purchase_timestamp"}
    ]
    validate_feature_columns(feat_only_cols)

    split_res = create_temporal_splits(
        features_df,
        labels_df,
        as_of=as_of,
        ratios=cfg["split"]["ratios"],
        test_followup_days=int(cfg["split"]["test_followup_days"]),
    )

    df_train = split_res.split_frames["train"]
    df_calib = split_res.split_frames["calib"]
    df_val = split_res.split_frames["val"]
    df_test = split_res.split_frames["test"]

    x_train = df_train[list(ALLOWED_FEATURES)]
    y_train = df_train["label"].to_numpy(dtype=int)
    x_calib = df_calib[list(ALLOWED_FEATURES)]
    y_calib = df_calib["label"].to_numpy(dtype=int)
    x_val = df_val[list(ALLOWED_FEATURES)]
    y_val = df_val["label"].to_numpy(dtype=int)
    x_test = df_test[list(ALLOWED_FEATURES)]
    y_test = df_test["label"].to_numpy(dtype=int)

    # Fit preprocessor STRICTLY on training split only
    preprocessor = _build_preprocessor()
    x_train_t = np.asarray(preprocessor.fit_transform(x_train), dtype=float)
    x_calib_t = np.asarray(preprocessor.transform(x_calib), dtype=float)
    x_val_t = np.asarray(preprocessor.transform(x_val), dtype=float)
    x_test_t = np.asarray(preprocessor.transform(x_test), dtype=float)

    estimators = _build_estimators(cfg, seed=seed)
    fitted_models: dict[str, Any] = {}
    calibrators: dict[str, SigmoidCalibrator] = {}
    val_scores_map: dict[str, dict[str, float]] = {}
    val_probs_map: dict[str, np.ndarray] = {}
    metrics_rows: list[dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for model_name, est in estimators.items():
            est.fit(x_train_t, y_train)
            fitted_models[model_name] = est

            # Fit sigmoid calibrator strictly on calibration split
            calib_raw = get_raw_scores(model_name, est, x_calib_t)
            calibrator = SigmoidCalibrator().fit(calib_raw, y_calib)
            calibrators[model_name] = calibrator

            # Evaluate on calibration and validation splits
            calib_prob = calibrator.predict_proba(calib_raw)
            calib_m = compute_classification_metrics(y_calib, calib_prob)
            metrics_rows.append(
                {
                    "model": model_name,
                    "split": "calib",
                    **calib_m,
                    "n_samples": len(y_calib),
                    "selected": False,
                }
            )

            val_raw = get_raw_scores(model_name, est, x_val_t)
            val_prob = calibrator.predict_proba(val_raw)
            val_m = compute_classification_metrics(y_val, val_prob)
            val_scores_map[model_name] = val_m
            val_probs_map[model_name] = val_prob
            metrics_rows.append(
                {
                    "model": model_name,
                    "split": "val",
                    **val_m,
                    "n_samples": len(y_val),
                    "selected": False,
                }
            )

    # Winner selection on validation split: max PR-AUC, tie-break min Brier, tie-break linear model
    winner_name = sorted(
        val_scores_map.keys(),
        key=lambda m: (
            -val_scores_map[m]["pr_auc"],
            val_scores_map[m]["brier"],
            MODEL_PRIORITY[m],
        ),
    )[0]

    for row in metrics_rows:
        if row["model"] == winner_name and row["split"] == "val":
            row["selected"] = True

    # Threshold determined ONLY on validation split by pre-registered capacity ratio
    capacity_ratio = float(cfg["threshold"]["capacity_ratio"])
    threshold = select_threshold_by_capacity(val_probs_map[winner_name], capacity_ratio=capacity_ratio)

    # Frozen test split: score ONCE for winner (plus reference test evaluation for comparison table)
    test_probs_by_model: dict[str, np.ndarray] = {}
    for model_name, est in fitted_models.items():
        test_raw = get_raw_scores(model_name, est, x_test_t)
        test_prob = calibrators[model_name].predict_proba(test_raw)
        test_probs_by_model[model_name] = test_prob
        test_m = compute_classification_metrics(y_test, test_prob)
        metrics_rows.append(
            {
                "model": model_name,
                "split": "test",
                **test_m,
                "n_samples": len(y_test),
                "selected": model_name == winner_name,
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    winner_test_prob = test_probs_by_model[winner_name]
    calibration_df = compute_calibration_curve_10bin(
        y_test,
        winner_test_prob,
        n_bins=int(cfg["calibration"].get("n_bins", 10)),
    )

    # SHAP explanations on raw score using training background only
    bg_sample = x_train.iloc[: min(200, len(x_train))].copy()
    explain_sample = x_test.iloc[: min(250, len(x_test))].copy()
    shap_exps = compute_shap_explanations(
        winner_name,
        fitted_models[winner_name],
        preprocessor,
        bg_sample,
        explain_sample,
        top_k=5,
    )
    shap_top_df = summarize_global_shap(shap_exps)
    max_additivity_err = max((e.additivity_error for e in shap_exps), default=0.0)

    # Offline subsidy / reroute policy sensitivity matrix on test split
    policy_df = compute_policy_matrix(
        winner_test_prob,
        threshold=threshold,
        capacity_ratio=capacity_ratio,
        policy_config=cfg["policy"],
    )

    # Persist artifacts to outputs/model/{run_id}/
    eff_run_id = run_id or f"run_{meta['snapshot_id']}_{seed}"
    model_version = f"v{cfg.get('version', '1.0.0')}-{winner_name}-{eff_run_id}"
    base_dir = (outputs_root or (OUTPUTS_DIR / "model")) / eff_run_id
    base_dir.mkdir(parents=True, exist_ok=True)

    # Extract known category vocab from fitted OHE for online warnings
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    known_categories = {
        feat: [str(v) for v in cats]
        for feat, cats in zip(CATEGORICAL_FEATURES, ohe.categories_, strict=True)
    }

    bundle = {
        "model_version": model_version,
        "run_id": eff_run_id,
        "snapshot_id": meta["snapshot_id"],
        "winner_model": winner_name,
        "estimator": fitted_models[winner_name],
        "preprocessor": preprocessor,
        "calibrator": calibrators[winner_name],
        "threshold": threshold,
        "capacity_ratio": capacity_ratio,
        "allowed_features": list(ALLOWED_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "known_categories": known_categories,
        "background_df": bg_sample,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    bundle_path = base_dir / "model_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    bundle_digest = _file_sha256(bundle_path)

    split_manifest = split_res.to_split_manifest()
    feature_manifest = {
        "model_version": model_version,
        "run_id": eff_run_id,
        "snapshot_id": meta["snapshot_id"],
        "winner_model": winner_name,
        "bundle_sha256": bundle_digest,
        "seed": seed,
        "threshold": threshold,
        "capacity_ratio": capacity_ratio,
        "allowed_features": list(ALLOWED_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "known_categories": known_categories,
        "max_shap_additivity_error": max_additivity_err,
        "static_dimension_assumption": (
            "Customer, seller, and product attributes reflect the loaded warehouse snapshot; "
            "point-in-time historical dimension versioning is not claimed beyond t0 order records."
        ),
        "shap_caveat": (
            "SHAP values explain raw model log-odds margin (sum(SHAP) + base_value == raw_score), "
            "not calibrated probability deltas or causal effects."
        ),
    }

    (base_dir / "split.json").write_text(
        json.dumps(split_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (base_dir / "feature_manifest.json").write_text(
        json.dumps(feature_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics_df.to_csv(base_dir / "metrics.csv", index=False)
    calibration_df.to_csv(base_dir / "calibration.csv", index=False)
    shap_top_df.to_csv(base_dir / "shap_top.csv", index=False)
    policy_df.to_csv(base_dir / "policy_matrix.csv", index=False)

    latest_pointer = (outputs_root or (OUTPUTS_DIR / "model")) / "latest.json"
    latest_pointer.write_text(
        json.dumps(
            {
                "run_id": eff_run_id,
                "model_version": model_version,
                "winner_model": winner_name,
                "artifact_dir": base_dir.name,
                "bundle_sha256": bundle_digest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return TrainingArtifacts(
        run_id=eff_run_id,
        model_version=model_version,
        winner_model=winner_name,
        threshold=threshold,
        output_dir=base_dir,
        split_manifest=split_manifest,
        feature_manifest=feature_manifest,
        metrics_df=metrics_df,
        calibration_df=calibration_df,
        shap_top_df=shap_top_df,
        policy_matrix_df=policy_df,
    )
