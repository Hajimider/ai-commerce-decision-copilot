"""Probability calibration (Sigmoid/Platt), evaluation metrics, and capacity thresholding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class SigmoidCalibrator:
    """Platt/sigmoid probability calibrator fitted strictly on the calibration split."""

    slope: float = 1.0
    intercept: float = 0.0

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray) -> SigmoidCalibrator:
        x = np.asarray(raw_scores, dtype=float).reshape(-1, 1)
        y = np.asarray(y_true, dtype=int)
        if len(np.unique(y)) < 2:
            raise ValueError("Calibration split must contain both positive and negative classes.")
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(x, y)
        self.slope = float(lr.coef_[0, 0])
        self.intercept = float(lr.intercept_[0])
        return self

    def predict_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        x = np.asarray(raw_scores, dtype=float)
        z = np.clip(self.slope * x + self.intercept, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC (Average Precision step integral), and mean Brier score."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(np.unique(y)) < 2:
        raise ValueError("Cannot compute ROC-AUC/PR-AUC on single-class target.")
    roc_auc = float(roc_auc_score(y, p))
    pr_auc = float(average_precision_score(y, p))
    brier = float(np.mean((p - y) ** 2))
    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "brier": round(brier, 6),
    }


def compute_calibration_curve_10bin(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute 10-bin calibration table (quantile-free equal-width bins [0,1] + fallback counts)."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    rows: list[dict[str, Any]] = []
    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        mask = (p >= lo) & (p <= hi) if idx == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_pred = float(p[mask].mean())
            obs_rate = float(y[mask].mean())
            gap = abs(mean_pred - obs_rate)
        else:
            mean_pred = float((lo + hi) / 2.0)
            obs_rate = float("nan")
            gap = float("nan")
        rows.append(
            {
                "bin": idx + 1,
                "bin_low": round(lo, 4),
                "bin_high": round(hi, 4),
                "count": cnt,
                "mean_predicted_prob": round(mean_pred, 6),
                "observed_delay_rate": None if np.isnan(obs_rate) else round(obs_rate, 6),
                "abs_gap": None if np.isnan(gap) else round(gap, 6),
            }
        )
    return pd.DataFrame(rows)


def select_threshold_by_capacity(
    y_prob: np.ndarray,
    capacity_ratio: float = 0.15,
) -> float:
    """Select risk threshold on validation set corresponding to pre-registered intervention capacity."""
    p = np.asarray(y_prob, dtype=float)
    if len(p) == 0:
        raise ValueError("Validation probabilities cannot be empty.")
    if not (0.0 < capacity_ratio <= 1.0):
        raise ValueError("capacity_ratio must be in (0, 1].")
    quantile = max(0.0, min(1.0, 1.0 - capacity_ratio))
    return float(round(float(np.quantile(p, quantile)), 6))
