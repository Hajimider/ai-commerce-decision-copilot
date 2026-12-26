"""Deterministic registered tools with versioned cache keys and OpenAI Tool Calling schemas."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import Any

from commerce_copilot import __version__
from commerce_copilot.api.schemas import (
    AttributionRequest,
    AttributionResult,
    Contribution,
    DelayRequest,
    DelayResult,
    GroupEffect,
    MetricRow,
    QueryIntent,
    QueryTable,
)
from commerce_copilot.attribution.kitagawa import compute_kitagawa
from commerce_copilot.data.repository import DataRepository
from commerce_copilot.risk.predict import DelayPredictor
from commerce_copilot.semantic.catalog import MetricCatalog, QueryIntentSpec
from commerce_copilot.semantic.compiler import compile_intent
from commerce_copilot.semantic.executor import SafeQueryExecutor
from commerce_copilot.semantic.guard import validate_and_seal_query

TOOL_VERSION = "1.0.0"


@dataclass(frozen=True)
class ToolEnvelope:
    """Standard deterministic wrapper returned by every registered tool."""

    tool_name: str
    call_id: str
    trace_id: str
    snapshot_id: str
    input_hash: str
    tool_version: str
    units: dict[str, str]
    payload: QueryTable | DelayResult | AttributionResult
    query_hash: str | None = None
    extra_meta: dict[str, Any] | None = None


class CopilotToolkit:
    """Registers query_metric, predict_delay, and explain_change with snapshot/version cache keys."""

    def __init__(
        self,
        repository: DataRepository,
        catalog: MetricCatalog,
        executor: SafeQueryExecutor,
        predictor: DelayPredictor | None = None,
    ) -> None:
        self.repository = repository
        self.catalog = catalog
        self.executor = executor
        self.predictor = predictor
        self._cache: dict[str, ToolEnvelope] = {}

    @property
    def snapshot_id(self) -> str:
        return str(self.repository.get_snapshot_meta()["snapshot_id"])

    @property
    def model_version(self) -> str:
        return self.predictor.model_version if self.predictor is not None else "unloaded"

    def _hash_input(self, tool_name: str, payload_dict: dict[str, Any]) -> str:
        raw = json.dumps(
            {
                "tool": tool_name,
                "payload": payload_dict,
                "snapshot_id": self.snapshot_id,
                "dictionary_version": self.catalog.version,
                "model_version": self.model_version,
                "tool_version": TOOL_VERSION,
            },
            sort_keys=True,
            default=str,
            ensure_ascii=False,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def query_metric(
        self,
        intent: QueryIntent,
        *,
        trace_id: str | None = None,
    ) -> ToolEnvelope:
        eff_trace = trace_id or uuid.uuid4().hex[:16]
        input_hash = self._hash_input("query_metric", intent.model_dump(mode="json"))
        spec = QueryIntentSpec(
            metric=intent.metric,
            dimension=intent.dimension,
            start_month=intent.start_month,
            end_month=intent.end_month,
            filter_value=intent.filter_value,
            sort=intent.sort,
            limit=intent.limit,
        )
        compiled = compile_intent(spec, self.catalog)
        validated = validate_and_seal_query(compiled.sql, spec, self.catalog)
        exec_res = self.executor.execute(validated, trace_id=eff_trace)

        table = QueryTable(
            columns=exec_res.columns,
            rows=[
                MetricRow(
                    month=r.month,
                    dimension_value=r.dimension_value,
                    metric=r.metric,
                    value=r.value,
                    unit=r.unit,
                    null_reason=r.null_reason,
                )
                for r in exec_res.rows
            ],
            limit=exec_res.limit,
        )
        metric_spec = self.catalog.get_metric(intent.metric)
        env = ToolEnvelope(
            tool_name="query_metric",
            call_id=f"call_{uuid.uuid4().hex[:12]}",
            trace_id=eff_trace,
            snapshot_id=self.snapshot_id,
            input_hash=input_hash,
            tool_version=TOOL_VERSION,
            units={intent.metric: metric_spec.unit},
            payload=table,
            query_hash=validated.query_hash,
            extra_meta={"intent": intent.model_dump(mode="json"), "view": validated.view_name},
        )
        self._cache[input_hash] = env
        return env

    def predict_delay(
        self,
        req: DelayRequest,
        *,
        trace_id: str | None = None,
    ) -> ToolEnvelope:
        if self.predictor is None:
            raise RuntimeError("DelayPredictor is not loaded.")
        eff_trace = trace_id or uuid.uuid4().hex[:16]
        input_hash = self._hash_input("predict_delay", req.model_dump(mode="json"))

        pred = self.predictor.predict_one(req.model_dump())
        result = DelayResult(
            probability=pred.probability,
            threshold=pred.threshold,
            high_risk=pred.high_risk,
            model_version=pred.model_version,
            top=[
                Contribution(
                    feature=c.feature,
                    shap_value=c.shap_value,
                    direction=c.direction,
                )
                for c in pred.top
            ],
            warnings=pred.warnings,
            trace_id=eff_trace,
            snapshot_id=self.snapshot_id,
            version=__version__,
        )
        env = ToolEnvelope(
            tool_name="predict_delay",
            call_id=f"call_{uuid.uuid4().hex[:12]}",
            trace_id=eff_trace,
            snapshot_id=self.snapshot_id,
            input_hash=input_hash,
            tool_version=TOOL_VERSION,
            units={"probability": "ratio", "threshold": "ratio", "shap_value": "log_odds"},
            payload=result,
            extra_meta={
                "base_value": pred.base_value,
                "raw_score": pred.raw_score,
                "additivity_error": pred.additivity_error,
            },
        )
        self._cache[input_hash] = env
        return env

    def explain_change(
        self,
        req: AttributionRequest,
        *,
        trace_id: str | None = None,
    ) -> ToolEnvelope:
        eff_trace = trace_id or uuid.uuid4().hex[:16]
        input_hash = self._hash_input("explain_change", req.model_dump(mode="json"))

        kres = compute_kitagawa(
            self.repository,
            metric=req.metric,
            dimension=req.dimension,
            month=req.month,
            comparison=req.comparison,
            top_k=req.top_k,
        )
        result = AttributionResult(
            base=kres.base,
            current=kres.current,
            delta=kres.delta,
            unit=kres.unit,
            scale=kres.scale,
            groups=[
                GroupEffect(
                    key=g.key,
                    base_n=g.base_n,
                    current_n=g.current_n,
                    structure=g.structure,
                    within=g.within,
                    total=g.total,
                    imputed=g.imputed,
                )
                for g in kres.groups
            ],
            residual=kres.residual,
            trace_id=eff_trace,
            snapshot_id=self.snapshot_id,
            version=__version__,
        )
        env = ToolEnvelope(
            tool_name="explain_change",
            call_id=f"call_{uuid.uuid4().hex[:12]}",
            trace_id=eff_trace,
            snapshot_id=self.snapshot_id,
            input_hash=input_hash,
            tool_version=TOOL_VERSION,
            units={"metric": kres.unit},
            payload=result,
            extra_meta={
                "metric": kres.metric,
                "dimension": kres.dimension,
                "base_month": kres.base_month,
                "current_month": kres.current_month,
                "comparison": kres.comparison,
                "base_total_n": kres.base_total_n,
                "current_total_n": kres.current_total_n,
            },
        )
        self._cache[input_hash] = env
        return env

    @staticmethod
    def openai_tool_schemas() -> list[dict[str, Any]]:
        """OpenAI-compatible tool calling definitions (sanitized schemas only, no SQL)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "query_metric",
                    "description": "Query a governed monthly business metric from the semantic views.",
                    "parameters": QueryIntent.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "explain_change",
                    "description": "Run symmetric Kitagawa decomposition for monthly MoM/YoY delay_rate or gmv_brl change.",
                    "parameters": AttributionRequest.model_json_schema(),
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "predict_delay",
                    "description": "Predict fulfillment delay probability at purchase time t0 with SHAP drivers.",
                    "parameters": DelayRequest.model_json_schema(),
                },
            },
        ]
