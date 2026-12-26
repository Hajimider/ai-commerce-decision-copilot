"""FastAPI route definitions for health, metrics dictionary, prediction, attribution, and copilot."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Request

from commerce_copilot import __version__
from commerce_copilot.api.schemas import (
    AttributionRequest,
    AttributionResult,
    CopilotAnswer,
    CopilotRequest,
    DelayRequest,
    DelayResult,
    Health,
    MetricDefinition,
    MetricPage,
)
from commerce_copilot.copilot.router import ServiceUnavailableError

router = APIRouter()


def _trace_id(request: Request) -> str:
    tid = getattr(request.state, "trace_id", None)
    if tid:
        return str(tid)
    new_tid = uuid.uuid4().hex[:16]
    request.state.trace_id = new_tid
    return new_tid


@router.get("/healthz", response_model=Health)
def healthz(request: Request) -> Health:
    state = request.app.state
    meta = state.repository.get_snapshot_meta()
    predictor = state.predictor
    return Health(
        ready=predictor is not None,
        source=str(meta.get("source", "demo")),
        model_version=predictor.model_version if predictor is not None else "unloaded",
        trace_id=_trace_id(request),
        snapshot_id=str(meta["snapshot_id"]),
        version=__version__,
    )


@router.get("/v1/metrics", response_model=MetricPage)
def get_metrics(request: Request) -> MetricPage:
    state = request.app.state
    meta = state.repository.get_snapshot_meta()
    items = [MetricDefinition(**m.to_dict()) for m in state.catalog.list_metrics()]
    return MetricPage(
        items=items,
        dictionary_version=state.catalog.version,
        trace_id=_trace_id(request),
        snapshot_id=str(meta["snapshot_id"]),
        version=__version__,
    )


@router.post("/v1/predict/delay", response_model=DelayResult)
def predict_delay(payload: DelayRequest, request: Request) -> DelayResult:
    state = request.app.state
    if state.predictor is None:
        raise ServiceUnavailableError("Frozen delay prediction model is not loaded.")
    env = state.toolkit.predict_delay(payload, trace_id=_trace_id(request))
    assert isinstance(env.payload, DelayResult)
    return env.payload


@router.post("/v1/attribution/explain", response_model=AttributionResult)
def explain_attribution(payload: AttributionRequest, request: Request) -> AttributionResult:
    state = request.app.state
    env = state.toolkit.explain_change(payload, trace_id=_trace_id(request))
    assert isinstance(env.payload, AttributionResult)
    return env.payload


@router.post("/v1/copilot/query", response_model=CopilotAnswer)
def copilot_query(payload: CopilotRequest, request: Request) -> CopilotAnswer:
    state = request.app.state
    return state.copilot_router.handle(payload, trace_id=_trace_id(request))
