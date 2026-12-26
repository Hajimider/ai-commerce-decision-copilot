"""Closed purchase-time feature whitelist and leakage prevention guards."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

import pandas as pd

NUMERIC_FEATURES: tuple[str, ...] = (
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "item_count",
    "seller_count",
    "goods_brl",
    "freight_brl",
    "promised_days",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "customer_state",
    "primary_seller_state",
    "primary_category",
)

ALLOWED_FEATURES: tuple[str, ...] = (
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "customer_state",
    "primary_seller_state",
    "primary_category",
    "item_count",
    "seller_count",
    "goods_brl",
    "freight_brl",
    "promised_days",
)

ALLOWED_FEATURE_SET: frozenset[str] = frozenset(ALLOWED_FEATURES)

FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "order_approved_at",
        "shipping_limit_date",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_status",
        "review_score",
        "review_comment_title",
        "review_comment_message",
        "review_creation_date",
        "review_answer_timestamp",
        "payment_value",
        "payment_total_brl",
        "review_count",
        "label",
        "observed_at",
        "late_count",
        "delivered_count",
        "exclusion_reason",
        "actual_delivery_days",
        "approval_delay_hours",
        "customer_id",
        "customer_unique_id",
        "seller_id",
        "product_id",
        "order_estimated_delivery_date",
    }
)


class FeatureLeakageError(ValueError):
    """Raised when forbidden, future, or non-whitelisted columns enter training or inference."""


def validate_feature_columns(columns: Iterable[str]) -> list[str]:
    """Strictly verify that columns match the closed 11-feature whitelist.

    Rejects any forbidden column, any unlisted column, or any missing whitelisted column.
    """
    col_list = list(columns)
    col_set = set(col_list)

    if len(col_list) != len(col_set):
        raise FeatureLeakageError("Duplicate feature columns detected.")

    forbidden_found = sorted(col_set & FORBIDDEN_COLUMNS)
    if forbidden_found:
        raise FeatureLeakageError(
            f"Forbidden / post-purchase leakage columns rejected: {forbidden_found}"
        )

    unknown_found = sorted(col_set - ALLOWED_FEATURE_SET)
    if unknown_found:
        raise FeatureLeakageError(
            f"Unlisted columns outside closed feature whitelist rejected: {unknown_found}"
        )

    missing_found = sorted(ALLOWED_FEATURE_SET - col_set)
    if missing_found:
        raise FeatureLeakageError(
            f"Missing required whitelisted feature columns: {missing_found}"
        )

    return list(ALLOWED_FEATURES)


def extract_purchase_features(fact_order: pd.DataFrame) -> pd.DataFrame:
    """Build ml.v_purchase_features strictly from order_purchase_timestamp t0 and basket snapshot."""
    required = {
        "batch_id",
        "order_id",
        "order_purchase_timestamp",
        "customer_state",
        "primary_seller_state",
        "primary_category",
        "item_count",
        "seller_count",
        "goods_brl",
        "freight_brl",
        "promised_days",
    }
    missing = sorted(required - set(fact_order.columns))
    if missing:
        raise FeatureLeakageError(f"fact_order missing required columns: {missing}")

    ts = pd.to_datetime(fact_order["order_purchase_timestamp"])
    out = pd.DataFrame(
        {
            "batch_id": fact_order["batch_id"].astype(str),
            "order_id": fact_order["order_id"].astype(str),
            "order_purchase_timestamp": ts,
            "purchase_month": ts.dt.month.astype(int),
            "purchase_weekday": ts.dt.weekday.astype(int),
            "purchase_hour": ts.dt.hour.astype(int),
            "customer_state": fact_order["customer_state"].fillna("UNKNOWN").astype(str),
            "primary_seller_state": fact_order["primary_seller_state"].fillna("UNKNOWN").astype(str),
            "primary_category": fact_order["primary_category"].fillna("UNKNOWN").astype(str),
            "item_count": pd.to_numeric(fact_order["item_count"], errors="coerce").fillna(0).astype(int),
            "seller_count": pd.to_numeric(fact_order["seller_count"], errors="coerce").fillna(0).astype(int),
            "goods_brl": pd.to_numeric(fact_order["goods_brl"], errors="coerce").fillna(0.0).astype(float),
            "freight_brl": pd.to_numeric(fact_order["freight_brl"], errors="coerce").fillna(0.0).astype(float),
            "promised_days": pd.to_numeric(fact_order["promised_days"], errors="coerce"),
        }
    )
    validate_feature_columns(out.columns.drop(["batch_id", "order_id", "order_purchase_timestamp"]))
    return out


def extract_single_order_features(payload: Mapping[str, Any]) -> pd.DataFrame:
    """Convert an online DelayRequest-like mapping into a 1-row strictly validated feature DataFrame."""
    forbidden_in_payload = sorted(set(payload.keys()) & FORBIDDEN_COLUMNS)
    if forbidden_in_payload:
        raise FeatureLeakageError(
            f"Online prediction payload contains forbidden columns: {forbidden_in_payload}"
        )

    allowed_input_keys = {
        "order_purchase_timestamp",
        "customer_state",
        "primary_seller_state",
        "primary_category",
        "item_count",
        "seller_count",
        "goods_brl",
        "freight_brl",
        "promised_days",
    }
    extra_keys = sorted(set(payload.keys()) - allowed_input_keys)
    if extra_keys:
        raise FeatureLeakageError(
            f"Online prediction payload contains unexpected fields: {extra_keys}"
        )

    raw_ts = payload.get("order_purchase_timestamp")
    if isinstance(raw_ts, str):
        ts = datetime.fromisoformat(raw_ts)
    elif isinstance(raw_ts, datetime):
        ts = raw_ts
    else:
        raise FeatureLeakageError("order_purchase_timestamp must be a valid datetime.")

    promised = payload.get("promised_days")
    if promised is not None and float(promised) < 0:
        raise ValueError("promised_days must be non-negative.")

    row = {
        "purchase_month": int(ts.month),
        "purchase_weekday": int(ts.weekday()),
        "purchase_hour": int(ts.hour),
        "customer_state": str(payload.get("customer_state") or "UNKNOWN").strip() or "UNKNOWN",
        "primary_seller_state": str(payload.get("primary_seller_state") or "UNKNOWN").strip()
        or "UNKNOWN",
        "primary_category": str(payload.get("primary_category") or "UNKNOWN").strip() or "UNKNOWN",
        "item_count": int(payload["item_count"]),
        "seller_count": int(payload["seller_count"]),
        "goods_brl": float(payload["goods_brl"]),
        "freight_brl": float(payload["freight_brl"]),
        "promised_days": float(promised) if promised is not None else float("nan"),
    }
    df = pd.DataFrame([row], columns=list(ALLOWED_FEATURES))
    validate_feature_columns(df.columns)
    return df


def build_delay_labels(fact_order: pd.DataFrame, as_of: datetime) -> pd.DataFrame:
    """Construct ml.v_delay_label strictly for delivered, evaluable orders with explicit exclusion reasons."""
    purchase_ts = pd.to_datetime(fact_order["order_purchase_timestamp"])
    est_ts = pd.to_datetime(fact_order["order_estimated_delivery_date"], errors="coerce")
    deliv_ts = pd.to_datetime(fact_order["order_delivered_customer_date"], errors="coerce")
    status = fact_order["order_status"].astype(str)
    as_of_ts = pd.Timestamp(as_of)

    labels: list[int | None] = []
    reasons: list[str] = []

    for st, p_t, e_t, d_t in zip(status, purchase_ts, est_ts, deliv_ts, strict=True):
        if st == "canceled":
            labels.append(None)
            reasons.append("canceled")
        elif st != "delivered" or pd.isna(d_t):
            labels.append(None)
            reasons.append("not_delivered")
        elif pd.isna(e_t):
            labels.append(None)
            reasons.append("missing_estimated_date")
        elif d_t < p_t or e_t.normalize() < p_t.normalize():
            labels.append(None)
            reasons.append("timestamp_inconsistent")
        elif d_t > as_of_ts:
            labels.append(None)
            reasons.append("right_censored")
        else:
            is_late = 1 if d_t.normalize() > e_t.normalize() else 0
            labels.append(is_late)
            reasons.append("eligible")

    return pd.DataFrame(
        {
            "batch_id": fact_order["batch_id"].astype(str),
            "order_id": fact_order["order_id"].astype(str),
            "label": pd.Series(labels, dtype="Int64"),
            "observed_at": deliv_ts,
            "exclusion_reason": reasons,
        }
    )
