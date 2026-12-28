"""Strict Pydantic v2 request/response contracts (forbids extra fields & non-finite numbers)."""

from __future__ import annotations

import math
import re
from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MONTH_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=False)


class ResponseEnvelope(StrictModel):
    trace_id: str
    snapshot_id: str
    version: str


class ErrorResponse(StrictModel):
    code: str
    message: str
    trace_id: str


class Health(ResponseEnvelope):
    ready: bool
    source: str
    model_version: str


class MetricDefinition(StrictModel):
    metric_id: str
    display_name: str
    definition: str
    unit: str
    numerator: str
    denominator: str | None = None
    time_key: str
    dimensions: list[str]
    views: list[str]
    allowed_filters: list[str]
    version: str


class MetricPage(ResponseEnvelope):
    items: list[MetricDefinition]
    dictionary_version: str


class DelayRequest(StrictModel):
    order_purchase_timestamp: datetime = Field(
        ..., description="Order purchase timestamp at t0 (ISO-8601)."
    )
    customer_state: str = Field(
        ..., min_length=1, max_length=16, description="2-letter customer state code (e.g. SP, RJ)."
    )
    primary_seller_state: str = Field(
        ..., min_length=1, max_length=16, description="2-letter primary seller state code."
    )
    primary_category: str = Field(
        ..., min_length=1, max_length=128, description="Primary product category slug."
    )
    item_count: int = Field(..., ge=1, description="Number of items in the order (>= 1).")
    seller_count: int = Field(
        ..., ge=1, description="Number of distinct sellers (1 <= seller_count <= item_count)."
    )
    goods_brl: Decimal = Field(..., ge=Decimal("0"), description="Total goods value in BRL.")
    freight_brl: Decimal = Field(..., ge=Decimal("0"), description="Total freight value in BRL.")
    promised_days: int | None = Field(
        default=None, ge=0, description="Optional promised delivery days at purchase time."
    )

    @field_validator("goods_brl", "freight_brl")
    @classmethod
    def _check_finite_decimal(cls, v: Decimal) -> Decimal:
        if not v.is_finite():
            raise ValueError("Decimal value must be finite.")
        return v

    @model_validator(mode="after")
    def _check_seller_item_bounds(self) -> DelayRequest:
        if self.seller_count > self.item_count:
            raise ValueError("seller_count must be <= item_count.")
        return self


class Contribution(StrictModel):
    feature: str
    shap_value: float
    direction: Literal["up", "down", "neutral"]

    @field_validator("shap_value")
    @classmethod
    def _check_finite_float(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("shap_value must be finite.")
        return v


class DelayResult(ResponseEnvelope):
    probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    high_risk: bool
    model_version: str
    top: list[Contribution]
    warnings: list[str] = Field(default_factory=list)

    @field_validator("probability", "threshold")
    @classmethod
    def _check_finite_prob(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Probability/threshold must be finite.")
        return v


class AttributionRequest(StrictModel):
    metric: Literal["delay_rate", "gmv_brl"] = Field(
        ..., description="Governed metric for Kitagawa decomposition: 'delay_rate' or 'gmv_brl'."
    )
    dimension: Literal["state", "category"] = Field(
        ..., description="Grouping dimension: 'state' (按州) or 'category' (按品类)."
    )
    month: str = Field(..., description="Target/current month in YYYY-MM format (e.g. '2026-02').")
    comparison: Literal["mom", "yoy"] = Field(
        ..., description="Comparison period: 'mom' (环比/上月) or 'yoy' (同比/上年同月)."
    )
    top_k: int = Field(
        default=8, ge=1, le=20, description="Maximum number of top contributors to show (default 8)."
    )

    @field_validator("month")
    @classmethod
    def _check_month(cls, v: str) -> str:
        if not MONTH_PATTERN.match(v):
            raise ValueError("month must follow YYYY-MM format.")
        return v


class GroupEffect(StrictModel):
    key: str
    base_n: int
    current_n: int
    structure: Decimal
    within: Decimal
    total: Decimal
    imputed: bool


class AttributionResult(ResponseEnvelope):
    base: Decimal
    current: Decimal
    delta: Decimal
    unit: str
    scale: Decimal
    groups: list[GroupEffect]
    residual: Decimal


class QueryIntent(StrictModel):
    metric: Literal["order_count", "delivered_count", "late_count", "gmv_brl", "delay_rate"] = Field(
        ...,
        description=(
            "Governed metric ID: order_count, delivered_count, late_count, gmv_brl, or delay_rate."
        ),
    )
    dimension: Literal["state", "category"] | None = Field(
        default=None,
        description=(
            "Optional breakdown/filter dimension ('state' or 'category'). "
            "Use null for platform-wide totals; set when grouping by state/category OR filtering a specific state/category."
        ),
    )
    start_month: str = Field(
        ..., description="Inclusive start month in YYYY-MM format (e.g. '2026-02')."
    )
    end_month: str = Field(
        ...,
        description=(
            "Exclusive upper-bound month in YYYY-MM format (half-open interval [start_month, end_month)). "
            "Must be strictly after start_month. Example: single month '2026-02' -> end_month='2026-03'; "
            "'2026-01' to '2026-02' inclusive -> start_month='2026-01', end_month='2026-03'."
        ),
    )
    filter_value: str | None = Field(
        default=None,
        max_length=128,
        description=(
            "Optional exact filter value for the chosen dimension (e.g. state code 'SP'/'RJ'/'PE'/'MG' "
            "or category slug 'furniture_decor'/'health_beauty'/'toys'). Requires dimension to be non-null."
        ),
    )
    sort: Literal["month_asc", "value_desc"] = Field(
        default="month_asc",
        description=(
            "Sort order: 'month_asc' for chronological/default listing; "
            "'value_desc' when user requests ranking/top-N/highest/descending (排名前N/降序/最高)."
        ),
    )
    limit: int = Field(
        default=200,
        ge=1,
        le=200,
        description="Maximum rows to return (1..200). Set to N when user asks for top N (前N), else 200.",
    )

    @field_validator("start_month", "end_month")
    @classmethod
    def _check_months(cls, v: str) -> str:
        if not MONTH_PATTERN.match(v):
            raise ValueError("Month must follow YYYY-MM format.")
        return v

    @model_validator(mode="after")
    def _check_filter_and_range(self) -> QueryIntent:
        if self.filter_value is not None and self.dimension is None:
            raise ValueError("filter_value requires dimension ('state' or 'category').")
        if self.end_month <= self.start_month:
            raise ValueError("end_month must be strictly after start_month.")
        return self


class MetricRow(StrictModel):
    month: str
    dimension_value: str | None = None
    metric: str
    value: Decimal | None = None
    unit: str
    null_reason: str | None = None


class QueryTable(StrictModel):
    columns: list[str]
    rows: list[MetricRow]
    limit: int = Field(..., ge=1, le=200)


class Evidence(StrictModel):
    call_id: str
    path: str
    row_key: str
    raw: Decimal | float | int | str | None = None
    unit: str
    display: str


class CopilotRequest(StrictModel):
    question: str = Field(..., min_length=1, max_length=1000)
    mode: Literal["offline", "online"] = "offline"
    context: DelayRequest | AttributionRequest | QueryIntent | None = None


class CopilotAnswer(ResponseEnvelope):
    status: Literal["answer", "clarify", "refuse"]
    mode: Literal["offline", "online"]
    summary: str
    missing_fields: list[str] = Field(default_factory=list)
    result: QueryTable | DelayResult | AttributionResult | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    reason_code: str
