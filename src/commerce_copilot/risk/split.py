"""Full natural-month 4-way temporal split with maturity/right-censoring enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from commerce_copilot.risk.features import ALLOWED_FEATURES, validate_feature_columns


class SplitValidationError(ValueError):
    """Raised when temporal split boundaries, maturity, or class presence checks fail."""


@dataclass
class TemporalSplitResult:
    """Frozen temporal split data and diagnostic metadata."""

    boundaries: dict[str, str]
    months_by_split: dict[str, list[str]]
    split_frames: dict[str, pd.DataFrame]
    diagnostics: dict[str, dict[str, Any]]
    as_of: str
    test_followup_days: int

    def to_split_manifest(self) -> dict[str, Any]:
        return {
            "boundaries": self.boundaries,
            "months_by_split": self.months_by_split,
            "as_of": self.as_of,
            "test_followup_days": self.test_followup_days,
            "diagnostics": self.diagnostics,
        }


def _next_month_start(month_str: str) -> pd.Timestamp:
    year, month = (int(p) for p in month_str.split("-"))
    if month == 12:
        return pd.Timestamp(year + 1, 1, 1)
    return pd.Timestamp(year, month + 1, 1)


def _month_start(month_str: str) -> pd.Timestamp:
    year, month = (int(p) for p in month_str.split("-"))
    return pd.Timestamp(year, month, 1)


def create_temporal_splits(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    as_of: datetime,
    ratios: dict[str, float] | None = None,
    test_followup_days: int = 30,
) -> TemporalSplitResult:
    """Partition orders across complete natural months into train/calib/val/test (~60/10/10/20).

    Enforces:
    - T1 < T2 < T3 < T4 aligned strictly to natural month starts
    - Zero order_id overlap across splits
    - Label maturity: observed_at < segment_end (test allows pre-registered followup <= as_of)
    - Explicit reporting of right-censoring rate and positive rate per split
    - Hard stop if any split has only one class (never randomly resplits)
    """
    feat_cols = [
        c for c in features_df.columns if c not in {"batch_id", "order_id", "order_purchase_timestamp"}
    ]
    validate_feature_columns(feat_cols)

    eff_ratios = ratios or {"train": 0.60, "calib": 0.10, "val": 0.10, "test": 0.20}
    merged = features_df.merge(
        labels_df[["order_id", "label", "observed_at", "exclusion_reason"]],
        on="order_id",
        how="left",
        validate="one_to_one",
    ).copy()
    merged["order_purchase_timestamp"] = pd.to_datetime(merged["order_purchase_timestamp"])
    merged["observed_at"] = pd.to_datetime(merged["observed_at"], errors="coerce")
    merged["month"] = merged["order_purchase_timestamp"].dt.strftime("%Y-%m")
    merged = merged.sort_values(["order_purchase_timestamp", "order_id"]).reset_index(drop=True)

    months = sorted(merged["month"].unique().tolist())
    if len(months) < 4:
        raise SplitValidationError(
            f"At least 4 complete calendar months are required for 4-way temporal split; got {len(months)}"
        )

    month_counts = merged.groupby("month")["order_id"].count()
    total_n = int(month_counts.sum())
    cum_shares = month_counts.cumsum() / total_n

    # Choose complete-month cut indices i1 < i2 < i3 < len(months)
    target_t1 = eff_ratios["train"]
    target_t2 = target_t1 + eff_ratios["calib"]
    target_t3 = target_t2 + eff_ratios["val"]

    def _pick_cut(target: float, lo: int, hi: int) -> int:
        best_idx = lo
        best_dist = float("inf")
        for idx in range(lo, hi + 1):
            dist = abs(float(cum_shares.iloc[idx - 1]) - target)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx

    n_m = len(months)
    i1 = _pick_cut(target_t1, 1, n_m - 3)
    i2 = _pick_cut(target_t2, i1 + 1, n_m - 2)
    i3 = _pick_cut(target_t3, i2 + 1, n_m - 1)

    t1 = _month_start(months[i1])
    t2 = _month_start(months[i2])
    t3 = _month_start(months[i3])
    t4 = _next_month_start(months[-1])
    as_of_ts = pd.Timestamp(as_of)

    if not (t1 < t2 < t3 < t4):
        raise SplitValidationError("Temporal split boundaries must satisfy T1 < T2 < T3 < T4.")

    test_label_cutoff = min(t4 + timedelta(days=int(test_followup_days)), as_of_ts)

    split_specs = [
        ("train", merged["order_purchase_timestamp"] < t1, t1, months[:i1]),
        (
            "calib",
            (merged["order_purchase_timestamp"] >= t1) & (merged["order_purchase_timestamp"] < t2),
            t2,
            months[i1:i2],
        ),
        (
            "val",
            (merged["order_purchase_timestamp"] >= t2) & (merged["order_purchase_timestamp"] < t3),
            t3,
            months[i2:i3],
        ),
        (
            "test",
            (merged["order_purchase_timestamp"] >= t3) & (merged["order_purchase_timestamp"] < t4),
            test_label_cutoff,
            months[i3:],
        ),
    ]

    split_frames: dict[str, pd.DataFrame] = {}
    months_by_split: dict[str, list[str]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    seen_orders: set[str] = set()

    for name, mask, cutoff_ts, split_months in split_specs:
        seg = merged.loc[mask].copy()
        seg_orders = set(seg["order_id"].tolist())
        overlap = seen_orders & seg_orders
        if overlap:
            raise SplitValidationError(f"Duplicate order_ids detected across splits: {len(overlap)}")
        seen_orders.update(seg_orders)

        total_orders = len(seg)
        # Apply segment maturity cutoff: label only visible if observed_at < cutoff_ts
        matured_right_censored = (
            (seg["exclusion_reason"] == "eligible")
            & (seg["observed_at"].notna())
            & (seg["observed_at"] >= cutoff_ts)
        )
        seg.loc[matured_right_censored, "label"] = pd.NA
        seg.loc[matured_right_censored, "exclusion_reason"] = "right_censored"

        eligible = seg[seg["label"].notna()].copy()
        eligible["label"] = eligible["label"].astype(int)

        n_eligible = len(eligible)
        n_right_censored = int((seg["exclusion_reason"] == "right_censored").sum())
        exclusion_counts = {
            str(k): int(v) for k, v in seg["exclusion_reason"].value_counts().to_dict().items()
        }
        pos_count = int(eligible["label"].sum()) if n_eligible > 0 else 0
        neg_count = int(n_eligible - pos_count)
        pos_rate = float(pos_count / n_eligible) if n_eligible > 0 else 0.0
        right_censor_rate = float(n_right_censored / total_orders) if total_orders > 0 else 0.0

        diagnostics[name] = {
            "total_orders": total_orders,
            "eligible_orders": n_eligible,
            "coverage_rate": round(n_eligible / total_orders, 6) if total_orders > 0 else 0.0,
            "right_censored_orders": n_right_censored,
            "right_censored_rate": round(right_censor_rate, 6),
            "positive_count": pos_count,
            "negative_count": neg_count,
            "positive_rate": round(pos_rate, 6),
            "label_cutoff": cutoff_ts.isoformat(sep=" "),
            "exclusion_breakdown": exclusion_counts,
            "selection_bias_note": (
                "Labels exclude undelivered, canceled, invalid-timestamp, and right-censored orders "
                "beyond segment cutoff; positive rate reflects matured delivered orders only."
            ),
        }

        if pos_count == 0 or neg_count == 0:
            raise SplitValidationError(
                f"Split '{name}' lacks both classes (pos={pos_count}, neg={neg_count}). "
                "Stopping model ranking; random resplitting is forbidden."
            )

        keep_cols = ["order_id", "order_purchase_timestamp", *ALLOWED_FEATURES, "label"]
        split_frames[name] = eligible[keep_cols].reset_index(drop=True)
        months_by_split[name] = split_months

    return TemporalSplitResult(
        boundaries={
            "T0_min": merged["order_purchase_timestamp"].min().isoformat(sep=" "),
            "T1": t1.isoformat(sep=" "),
            "T2": t2.isoformat(sep=" "),
            "T3": t3.isoformat(sep=" "),
            "T4": t4.isoformat(sep=" "),
            "test_label_cutoff": test_label_cutoff.isoformat(sep=" "),
        },
        months_by_split=months_by_split,
        split_frames=split_frames,
        diagnostics=diagnostics,
        as_of=as_of_ts.isoformat(sep=" "),
        test_followup_days=int(test_followup_days),
    )
