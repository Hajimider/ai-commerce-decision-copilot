"""Metric dictionary loader and structured QueryIntent validator."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from commerce_copilot.config import load_metrics_config

MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
ALLOWED_METRICS = frozenset({"order_count", "delivered_count", "late_count", "gmv_brl", "delay_rate"})
ALLOWED_DIMENSIONS = frozenset({"state", "category"})
ALLOWED_SORTS = frozenset({"month_asc", "value_desc"})


@dataclass(frozen=True)
class MetricSpec:
    metric_id: str
    display_name: str
    definition: str
    unit: str
    numerator: str
    denominator: str | None
    time_key: str
    dimensions: tuple[str, ...]
    views: tuple[str, ...]
    allowed_filters: tuple[str, ...]
    version: str
    aliases: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "display_name": self.display_name,
            "definition": self.definition,
            "unit": self.unit,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "time_key": self.time_key,
            "dimensions": list(self.dimensions),
            "views": list(self.views),
            "allowed_filters": list(self.allowed_filters),
            "version": self.version,
        }


@dataclass(frozen=True)
class QueryIntentSpec:
    """Validated structured query intent."""

    metric: Literal["order_count", "delivered_count", "late_count", "gmv_brl", "delay_rate"]
    dimension: Literal["state", "category"] | None
    start_month: str
    end_month: str
    filter_value: str | None = None
    sort: Literal["month_asc", "value_desc"] = "month_asc"
    limit: int = 200

    def intent_hash(self) -> str:
        payload = json.dumps(
            {
                "metric": self.metric,
                "dimension": self.dimension,
                "start_month": self.start_month,
                "end_month": self.end_month,
                "filter_value": self.filter_value,
                "sort": self.sort,
                "limit": self.limit,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def month_to_index(month_str: str) -> int:
    if not MONTH_RE.match(month_str):
        raise ValueError(f"Invalid YYYY-MM month format: {month_str!r}")
    y, m = (int(p) for p in month_str.split("-"))
    return y * 12 + (m - 1)


def months_between(start_month: str, end_month: str) -> int:
    """Number of months in left-closed right-open interval [start_month, end_month)."""
    return month_to_index(end_month) - month_to_index(start_month)


class MetricCatalog:
    """Parses config/metrics.yaml and resolves views, columns, and intent rules."""

    def __init__(self, raw_cfg: dict[str, Any]) -> None:
        self.version: str = str(raw_cfg["version"])
        self.policy_version: str = str(raw_cfg.get("policy_version", "1.0.0"))
        self.max_month_span: int = int(raw_cfg.get("max_month_span", 24))
        self.default_limit: int = int(raw_cfg.get("default_limit", 200))
        self.max_limit: int = int(raw_cfg.get("max_limit", 200))

        self.views: dict[str, dict[str, Any]] = {}
        for view_name, v_spec in raw_cfg.get("views", {}).items():
            self.views[view_name] = {
                "dimension": str(v_spec["dimension"]),
                "columns": tuple(str(c) for c in v_spec["columns"]),
            }

        self._metrics: dict[str, MetricSpec] = {}
        for item in raw_cfg["metrics"]:
            spec = MetricSpec(
                metric_id=str(item["metric_id"]),
                display_name=str(item.get("display_name", item["metric_id"])),
                definition=str(item["definition"]),
                unit=str(item["unit"]),
                numerator=str(item["numerator"]),
                denominator=str(item["denominator"]) if item.get("denominator") else None,
                time_key=str(item["time_key"]),
                dimensions=tuple(str(d) for d in item["dimensions"]),
                views=tuple(str(v) for v in item["views"]),
                allowed_filters=tuple(str(f) for f in item["allowed_filters"]),
                version=str(item["version"]),
                aliases=tuple(str(a) for a in item.get("aliases", [])),
            )
            self._metrics[spec.metric_id] = spec

    @classmethod
    def load(cls, config_dir: Path | None = None) -> MetricCatalog:
        return cls(load_metrics_config(config_dir=config_dir))

    def list_metrics(self) -> list[MetricSpec]:
        return list(self._metrics.values())

    def get_metric(self, metric_id: str) -> MetricSpec:
        if metric_id not in self._metrics:
            raise ValueError(f"Unknown metric_id: {metric_id!r}")
        return self._metrics[metric_id]

    def resolve_view(self, metric_id: str, dimension: str | None) -> str:
        """Determine the single allowed semantic view for (metric, dimension)."""
        spec = self.get_metric(metric_id)
        if dimension is None or dimension == "state":
            view = "sem.v_monthly_state"
        elif dimension == "category":
            view = "sem.v_monthly_category"
        else:
            raise ValueError(f"Unsupported dimension: {dimension!r}")
        if view not in spec.views:
            raise ValueError(f"Metric {metric_id!r} cannot be queried from view {view!r}")
        return view

    def validate_intent(self, intent: QueryIntentSpec) -> QueryIntentSpec:
        if intent.metric not in self._metrics:
            raise ValueError(f"Unknown metric: {intent.metric!r}")
        if intent.dimension is not None and intent.dimension not in ALLOWED_DIMENSIONS:
            raise ValueError(f"Unsupported dimension: {intent.dimension!r}")
        if intent.filter_value is not None and intent.dimension is None:
            raise ValueError("filter_value requires an explicit dimension ('state' or 'category').")
        if intent.sort not in ALLOWED_SORTS:
            raise ValueError(f"Unsupported sort mode: {intent.sort!r}")
        if not isinstance(intent.limit, int) or intent.limit < 1 or intent.limit > self.max_limit:
            raise ValueError(f"limit must be an integer in [1, {self.max_limit}].")

        span = months_between(intent.start_month, intent.end_month)
        if span <= 0:
            raise ValueError(
                f"Invalid left-closed right-open range [{intent.start_month}, {intent.end_month}): "
                "end_month must be strictly after start_month."
            )
        if span > self.max_month_span:
            raise ValueError(
                f"Month span {span} exceeds maximum allowed {self.max_month_span} months."
            )

        self.resolve_view(intent.metric, intent.dimension)
        return intent
