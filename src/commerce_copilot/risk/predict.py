"""Frozen artifact inference with strict feature/version checks and per-order SHAP."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from commerce_copilot.config import OUTPUTS_DIR
from commerce_copilot.risk.explain import (
    ShapContribution,
    compute_shap_explanations,
    get_raw_scores,
)
from commerce_copilot.risk.features import (
    ALLOWED_FEATURES,
    CATEGORICAL_FEATURES,
    extract_single_order_features,
    validate_feature_columns,
)


class PredictionSchemaError(ValueError):
    """Raised when online feature schema, order, or model version mismatches the frozen bundle."""


@dataclass(frozen=True)
class SingleOrderPrediction:
    probability: float
    threshold: float
    high_risk: bool
    model_version: str
    winner_model: str
    base_value: float
    raw_score: float
    additivity_error: float
    top: list[ShapContribution]
    warnings: list[str]


class DelayPredictor:
    """Loads a frozen model bundle and executes leakage-guarded single-order inference."""

    def __init__(self, bundle: dict[str, Any], manifest: dict[str, Any]) -> None:
        if bundle.get("model_version") != manifest.get("model_version"):
            raise PredictionSchemaError(
                f"Model version mismatch between bundle ({bundle.get('model_version')}) "
                f"and manifest ({manifest.get('model_version')})."
            )
        bundle_feats = list(bundle.get("allowed_features", []))
        manifest_feats = list(manifest.get("allowed_features", []))
        if bundle_feats != list(ALLOWED_FEATURES) or manifest_feats != list(ALLOWED_FEATURES):
            raise PredictionSchemaError(
                "Frozen bundle feature list does not exactly match the closed whitelist order."
            )

        self._bundle = bundle
        self._manifest = manifest

    @classmethod
    def from_artifact_dir(cls, artifact_dir: Path) -> DelayPredictor:
        bundle_path = artifact_dir / "model_bundle.joblib"
        manifest_path = artifact_dir / "feature_manifest.json"
        if not bundle_path.exists() or not manifest_path.exists():
            raise FileNotFoundError(f"Frozen model artifacts missing in {artifact_dir}")
        bundle = joblib.load(bundle_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return cls(bundle=bundle, manifest=manifest)

    @classmethod
    def from_latest(cls, models_root: Path | None = None) -> DelayPredictor:
        root = models_root or (OUTPUTS_DIR / "model")
        latest_path = root / "latest.json"
        if not latest_path.exists():
            raise FileNotFoundError(f"No trained model pointer found at {latest_path}")
        meta = json.loads(latest_path.read_text(encoding="utf-8"))
        artifact_dir = Path(meta["artifact_dir"])
        if not artifact_dir.exists():
            artifact_dir = root / meta["run_id"]
        return cls.from_artifact_dir(artifact_dir)

    @property
    def model_version(self) -> str:
        return str(self._bundle["model_version"])

    @property
    def winner_model(self) -> str:
        return str(self._bundle["winner_model"])

    @property
    def threshold(self) -> float:
        return float(self._bundle["threshold"])

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    def predict_one(
        self,
        payload: Mapping[str, Any],
        *,
        expected_model_version: str | None = None,
    ) -> SingleOrderPrediction:
        if expected_model_version and expected_model_version != self.model_version:
            raise PredictionSchemaError(
                f"Requested model_version {expected_model_version!r} != loaded {self.model_version!r}"
            )

        x_df = extract_single_order_features(payload)
        if list(x_df.columns) != list(ALLOWED_FEATURES):
            raise PredictionSchemaError("Feature column order mismatch during inference.")
        validate_feature_columns(x_df.columns)

        warnings_list: list[str] = []
        if np.isnan(float(x_df.loc[0, "promised_days"])):
            warnings_list.append("promised_days 缺失，已使用训练期中位数填补。")

        known_cats: dict[str, list[str]] = self._bundle.get("known_categories", {})
        for cat_col in CATEGORICAL_FEATURES:
            val = str(x_df.loc[0, cat_col])
            if val not in set(known_cats.get(cat_col, [])):
                warnings_list.append(f"{cat_col}={val} 为训练期未见类别，已按未知类别处理。")

        preprocessor = self._bundle["preprocessor"]
        estimator = self._bundle["estimator"]
        calibrator = self._bundle["calibrator"]
        winner = self.winner_model

        x_t = np.asarray(preprocessor.transform(x_df), dtype=float)
        raw_score = float(get_raw_scores(winner, estimator, x_t)[0])
        prob = float(np.clip(calibrator.predict_proba(np.array([raw_score]))[0], 0.0, 1.0))

        shap_exp = compute_shap_explanations(
            winner,
            estimator,
            preprocessor,
            self._bundle["background_df"],
            x_df,
            top_k=5,
        )[0]

        return SingleOrderPrediction(
            probability=round(prob, 6),
            threshold=round(self.threshold, 6),
            high_risk=bool(prob >= self.threshold),
            model_version=self.model_version,
            winner_model=winner,
            base_value=shap_exp.base_value,
            raw_score=shap_exp.raw_score,
            additivity_error=shap_exp.additivity_error,
            top=shap_exp.top_contributions,
            warnings=warnings_list,
        )
