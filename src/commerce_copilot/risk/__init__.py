"""Leakage-proof fulfillment delay risk modeling, calibration, SHAP, and policy sensitivity."""

from commerce_copilot.risk.calibration import (
    SigmoidCalibrator,
    compute_calibration_curve_10bin,
    compute_classification_metrics,
    select_threshold_by_capacity,
)
from commerce_copilot.risk.explain import (
    ShapAdditivityError,
    ShapExplanation,
    compute_shap_explanations,
    summarize_global_shap,
)
from commerce_copilot.risk.features import (
    ALLOWED_FEATURES,
    CATEGORICAL_FEATURES,
    FORBIDDEN_COLUMNS,
    NUMERIC_FEATURES,
    FeatureLeakageError,
    build_delay_labels,
    extract_purchase_features,
    extract_single_order_features,
    validate_feature_columns,
)
from commerce_copilot.risk.policy import compute_policy_matrix
from commerce_copilot.risk.predict import DelayPredictor, PredictionSchemaError
from commerce_copilot.risk.split import (
    SplitValidationError,
    TemporalSplitResult,
    create_temporal_splits,
)
from commerce_copilot.risk.train import TrainingArtifacts, train_and_evaluate

__all__ = [
    "ALLOWED_FEATURES",
    "CATEGORICAL_FEATURES",
    "DelayPredictor",
    "FORBIDDEN_COLUMNS",
    "FeatureLeakageError",
    "NUMERIC_FEATURES",
    "PredictionSchemaError",
    "ShapAdditivityError",
    "ShapExplanation",
    "SigmoidCalibrator",
    "SplitValidationError",
    "TemporalSplitResult",
    "TrainingArtifacts",
    "build_delay_labels",
    "compute_calibration_curve_10bin",
    "compute_classification_metrics",
    "compute_policy_matrix",
    "compute_shap_explanations",
    "create_temporal_splits",
    "extract_purchase_features",
    "extract_single_order_features",
    "select_threshold_by_capacity",
    "summarize_global_shap",
    "train_and_evaluate",
    "validate_feature_columns",
]
