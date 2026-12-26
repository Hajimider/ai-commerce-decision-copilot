"""FastAPI application factory, exception mapping, and optional static portal mounting."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from commerce_copilot import __version__
from commerce_copilot.api.routes import router as api_router
from commerce_copilot.api.schemas import ErrorResponse
from commerce_copilot.attribution.kitagawa import InsufficientDataError
from commerce_copilot.config import AppConfig, load_config
from commerce_copilot.copilot.evidence import EvidenceVerificationError
from commerce_copilot.copilot.router import CopilotRouter, ServiceUnavailableError
from commerce_copilot.copilot.tools import CopilotToolkit
from commerce_copilot.data.repository import DataRepository, PostgresRepository, SnapshotRepository
from commerce_copilot.risk.features import FeatureLeakageError
from commerce_copilot.risk.predict import DelayPredictor, PredictionSchemaError
from commerce_copilot.semantic.catalog import MetricCatalog
from commerce_copilot.semantic.executor import QueryTimeoutError, SafeQueryExecutor
from commerce_copilot.semantic.guard import SqlGuardError


def _get_trace_id(request: Request) -> str:
    tid = getattr(request.state, "trace_id", None)
    if tid:
        return str(tid)
    new_tid = uuid.uuid4().hex[:16]
    request.state.trace_id = new_tid
    return new_tid


def create_app(
    *,
    config: AppConfig | None = None,
    repository: DataRepository | None = None,
    predictor: DelayPredictor | None = None,
    catalog: MetricCatalog | None = None,
    portal_dir: Path | None = None,
) -> FastAPI:
    """Create and wire the FastAPI application with strict error mapping."""
    cfg = config or load_config()
    eff_catalog = catalog or MetricCatalog.load(cfg.config_dir)

    if repository is not None:
        eff_repo = repository
    elif cfg.storage_mode == "postgres" and cfg.database_url:
        eff_repo = PostgresRepository(
            database_url=cfg.database_url,
            train_url=cfg.database_train_url,
            attribution_url=cfg.database_attribution_url,
        )
    else:
        eff_repo = SnapshotRepository.from_demo()

    eff_predictor = predictor
    if eff_predictor is None:
        try:
            eff_predictor = DelayPredictor.from_latest(cfg.outputs_dir / "model")
        except FileNotFoundError:
            eff_predictor = None

    query_db_url = cfg.database_query_url if cfg.storage_mode == "postgres" else None
    executor = SafeQueryExecutor(
        repository=eff_repo,
        catalog=eff_catalog,
        query_database_url=query_db_url,
    )
    toolkit = CopilotToolkit(
        repository=eff_repo,
        catalog=eff_catalog,
        executor=executor,
        predictor=eff_predictor,
    )
    copilot_router = CopilotRouter(toolkit=toolkit, config=cfg)

    application = FastAPI(
        title="AI 电商履约延迟预测与受控 Text-to-SQL 经营参谋",
        version=__version__,
    )
    application.state.config = cfg
    application.state.repository = eff_repo
    application.state.catalog = eff_catalog
    application.state.executor = executor
    application.state.predictor = eff_predictor
    application.state.toolkit = toolkit
    application.state.copilot_router = copilot_router

    @application.middleware("http")
    async def attach_trace_id(request: Request, call_next):
        request.state.trace_id = request.headers.get("X-Trace-Id") or uuid.uuid4().hex[:16]
        response = await call_next(request)
        response.headers["X-Trace-Id"] = request.state.trace_id
        return response

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        body = ErrorResponse(
            code="VALIDATION_ERROR",
            message=f"Invalid request parameters: {exc.errors()[0].get('msg', 'validation failed')}",
            trace_id=_get_trace_id(request),
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @application.exception_handler(FeatureLeakageError)
    async def handle_leakage_error(request: Request, exc: FeatureLeakageError) -> JSONResponse:
        body = ErrorResponse(
            code="FEATURE_LEAKAGE_REJECTED",
            message=str(exc),
            trace_id=_get_trace_id(request),
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @application.exception_handler(PredictionSchemaError)
    async def handle_pred_schema_error(request: Request, exc: PredictionSchemaError) -> JSONResponse:
        body = ErrorResponse(
            code="MODEL_SCHEMA_MISMATCH",
            message=str(exc),
            trace_id=_get_trace_id(request),
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @application.exception_handler(ValueError)
    async def handle_value_error(request: Request, exc: ValueError) -> JSONResponse:
        body = ErrorResponse(
            code="INVALID_ARGUMENT",
            message=str(exc),
            trace_id=_get_trace_id(request),
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @application.exception_handler(InsufficientDataError)
    async def handle_insufficient_data(request: Request, exc: InsufficientDataError) -> JSONResponse:
        body = ErrorResponse(
            code=exc.reason_code,
            message=str(exc),
            trace_id=_get_trace_id(request),
        )
        return JSONResponse(status_code=409, content=body.model_dump())

    @application.exception_handler(SqlGuardError)
    async def handle_sql_guard_error(request: Request, exc: SqlGuardError) -> JSONResponse:
        body = ErrorResponse(
            code=exc.reason_code,
            message="Query rejected by semantic AST sandbox.",
            trace_id=_get_trace_id(request),
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @application.exception_handler(EvidenceVerificationError)
    async def handle_evidence_error(request: Request, exc: EvidenceVerificationError) -> JSONResponse:
        body = ErrorResponse(
            code="EVIDENCE_MISMATCH",
            message=str(exc),
            trace_id=_get_trace_id(request),
        )
        return JSONResponse(status_code=502, content=body.model_dump())

    @application.exception_handler(ServiceUnavailableError)
    async def handle_unavailable(request: Request, exc: ServiceUnavailableError) -> JSONResponse:
        body = ErrorResponse(
            code="SERVICE_UNAVAILABLE",
            message=str(exc),
            trace_id=_get_trace_id(request),
        )
        return JSONResponse(status_code=503, content=body.model_dump())

    @application.exception_handler(QueryTimeoutError)
    async def handle_timeout(request: Request, exc: QueryTimeoutError) -> JSONResponse:
        body = ErrorResponse(
            code="QUERY_TIMEOUT",
            message="Query timed out inside read-only sandbox.",
            trace_id=_get_trace_id(request),
        )
        return JSONResponse(status_code=504, content=body.model_dump())

    application.include_router(api_router)

    # Mount static portal at / if portal/index.html exists
    eff_portal = portal_dir or cfg.portal_dir
    if (eff_portal / "index.html").exists():
        application.mount("/", StaticFiles(directory=str(eff_portal), html=True), name="portal")

    return application


app = create_app()
