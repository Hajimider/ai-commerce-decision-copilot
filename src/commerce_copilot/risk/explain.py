"""SHAP raw-score attribution with exact additivity verification and OHE feature grouping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap

from commerce_copilot.risk.features import ALLOWED_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


class ShapAdditivityError(RuntimeError):
    """Raised when sum(SHAP) + base_value deviates from raw model score."""


@dataclass(frozen=True)
class ShapContribution:
    feature: str
    shap_value: float
    direction: str


@dataclass(frozen=True)
class ShapExplanation:
    base_value: float
    raw_score: float
    additivity_error: float
    all_contributions: dict[str, float]
    top_contributions: list[ShapContribution]


def get_raw_scores(model_name: str, estimator: Any, x_trans: np.ndarray) -> np.ndarray:
    """Return raw model margin/log-odds score (NOT calibrated probability)."""
    if model_name == "logistic_regression":
        return np.asarray(estimator.decision_function(x_trans), dtype=float).ravel()
    if model_name == "lightgbm":
        return np.asarray(estimator.predict(x_trans, raw_score=True), dtype=float).ravel()
    if model_name == "xgboost":
        return np.asarray(estimator.predict(x_trans, output_margin=True), dtype=float).ravel()
    raise ValueError(f"Unsupported model_name for raw score: {model_name!r}")


def _build_parent_feature_map(preprocessor: Any) -> list[str]:
    """Map every column emitted by ColumnTransformer back to its parent feature in ALLOWED_FEATURES."""
    out_names = list(preprocessor.get_feature_names_out())
    parent_map: list[str] = []
    for col_name in out_names:
        # ColumnTransformer prefixes with 'num__' or 'cat__'
        stripped = col_name.split("__", 1)[1] if "__" in col_name else col_name
        if stripped in NUMERIC_FEATURES:
            parent_map.append(stripped)
            continue
        matched: str | None = None
        for cat_feat in CATEGORICAL_FEATURES:
            if stripped == cat_feat or stripped.startswith(f"{cat_feat}_"):
                matched = cat_feat
                break
        if matched is None:
            raise ValueError(f"Cannot map transformed feature {col_name!r} to parent whitelist feature.")
        parent_map.append(matched)
    return parent_map


def _normalize_shap_output(
    shap_vals: Any,
    expected_val: Any,
    n_samples: int,
    n_features: int,
) -> tuple[np.ndarray, float]:
    """Normalize shap_values and expected_value across shap versions and estimators to class-1 margin."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0], dtype=float)
    else:
        arr = np.asarray(shap_vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    arr = arr.reshape(n_samples, n_features)

    if isinstance(expected_val, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_val, dtype=float).ravel()
        base = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base = float(expected_val)
    return arr, base


def _compute_xgboost_margin_shap(
    estimator: Any,
    x_dense: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute exact TreeSHAP via XGBoost native pred_contribs (exact margin additivity across versions)."""
    import xgboost as xgb

    dmat = xgb.DMatrix(x_dense)
    contribs = np.asarray(estimator.get_booster().predict(dmat, pred_contribs=True), dtype=float)
    shap_matrix = contribs[:, :-1]
    base_val = float(contribs[0, -1])
    return shap_matrix, base_val


def compute_shap_explanations(
    model_name: str,
    estimator: Any,
    preprocessor: Any,
    x_background_df: pd.DataFrame,
    x_explain_df: pd.DataFrame,
    top_k: int = 5,
    tolerance: float = 1e-4,
) -> list[ShapExplanation]:
    """Compute SHAP explanations on raw scores, merge OHE columns, and assert exact additivity."""
    x_bg = preprocessor.transform(x_background_df[list(ALLOWED_FEATURES)])
    x_exp = preprocessor.transform(x_explain_df[list(ALLOWED_FEATURES)])
    if hasattr(x_bg, "toarray"):
        x_bg = x_bg.toarray()
    if hasattr(x_exp, "toarray"):
        x_exp = x_exp.toarray()
    x_bg = np.asarray(x_bg, dtype=float)
    x_exp = np.asarray(x_exp, dtype=float)

    raw_scores = get_raw_scores(model_name, estimator, x_exp)
    parent_map = _build_parent_feature_map(preprocessor)
    n_samples, n_features = x_exp.shape

    if model_name == "logistic_regression":
        # LinearExplainer with train background; exact additivity to decision_function
        explainer = shap.LinearExplainer(estimator, x_bg)
        sv_raw = explainer.shap_values(x_exp)
        shap_matrix, base_val = _normalize_shap_output(
            sv_raw, explainer.expected_value, n_samples, n_features
        )
    elif model_name == "lightgbm":
        explainer = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
        sv_raw = explainer.shap_values(x_exp)
        shap_matrix, base_val = _normalize_shap_output(
            sv_raw, explainer.expected_value, n_samples, n_features
        )
    elif model_name == "xgboost":
        try:
            explainer = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
            sv_raw = explainer.shap_values(x_exp)
            shap_matrix, base_val = _normalize_shap_output(
                sv_raw, explainer.expected_value, n_samples, n_features
            )
        except Exception:
            # Fallback to XGBoost native exact TreeSHAP if shap/xgb base_score string format conflicts
            shap_matrix, base_val = _compute_xgboost_margin_shap(estimator, x_exp)
    else:
        raise ValueError(f"Unsupported model for SHAP: {model_name!r}")

    explanations: list[ShapExplanation] = []
    for i in range(n_samples):
        grouped: dict[str, float] = {feat: 0.0 for feat in ALLOWED_FEATURES}
        for col_idx, parent_feat in enumerate(parent_map):
            grouped[parent_feat] += float(shap_matrix[i, col_idx])

        recon = base_val + sum(grouped.values())
        raw_val = float(raw_scores[i])
        err = abs(recon - raw_val)
        allowed_err = tolerance * max(1.0, abs(raw_val))
        if err > allowed_err:
            raise ShapAdditivityError(
                f"SHAP additivity failed for {model_name} row {i}: "
                f"base({base_val}) + sum({sum(grouped.values())}) = {recon} != raw({raw_val}), err={err}"
            )

        ordered = sorted(grouped.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
        top_list: list[ShapContribution] = []
        for feat, val in ordered[:top_k]:
            if val > 1e-12:
                direction = "up"
            elif val < -1e-12:
                direction = "down"
            else:
                direction = "neutral"
            top_list.append(
                ShapContribution(feature=feat, shap_value=round(val, 6), direction=direction)
            )

        explanations.append(
            ShapExplanation(
                base_value=round(base_val, 6),
                raw_score=round(raw_val, 6),
                additivity_error=float(err),
                all_contributions={k: round(v, 6) for k, v in grouped.items()},
                top_contributions=top_list,
            )
        )
    return explanations


def summarize_global_shap(explanations: list[ShapExplanation]) -> pd.DataFrame:
    """Aggregate mean(|SHAP|) and mean(SHAP) across evaluated orders for reporting."""
    if not explanations:
        return pd.DataFrame(
            columns=["rank", "feature", "mean_abs_shap", "mean_shap", "dominant_direction", "base_value"]
        )
    base_val = explanations[0].base_value
    rows: list[dict[str, Any]] = []
    for feat in ALLOWED_FEATURES:
        vals = np.array([e.all_contributions[feat] for e in explanations], dtype=float)
        mean_abs = float(np.mean(np.abs(vals)))
        mean_val = float(np.mean(vals))
        direction = "up" if mean_val > 1e-9 else ("down" if mean_val < -1e-9 else "neutral")
        rows.append(
            {
                "feature": feat,
                "mean_abs_shap": round(mean_abs, 6),
                "mean_shap": round(mean_val, 6),
                "dominant_direction": direction,
                "base_value": round(base_val, 6),
            }
        )
    df = (
        pd.DataFrame(rows)
        .sort_values(["mean_abs_shap", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    df.insert(0, "rank", range(1, len(df) + 1))
    return df
