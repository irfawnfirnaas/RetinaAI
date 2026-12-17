from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes.health import router as health_router
from app.api.routes.history import router as history_router
from app.api.routes.reports import router as reports_router
from app.api.routes.screening import router as screening_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.database.mongodb import mongo_manager
from app.models.model_loader import model_loader
from app.schemas.common import ApiErrorResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)

    # Ensure storage directories exist
    for subdir in ("uploads", "thumbnails", "visualizations", "reports"):
        (settings.resolved_storage_dir / subdir).mkdir(parents=True, exist_ok=True)

    await mongo_manager.connect(settings)
    model_loader.load_all(settings)
    logger.info("RetinaAI backend startup complete (env=%s).", settings.app_env)
    yield
    await mongo_manager.disconnect()
    logger.info("RetinaAI backend shutdown complete.")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Backend API for RetinaAI — An Explainable Deep Learning System for "
            "Diabetic Retinopathy Severity Grading and Retinal Lesion Localization "
            "(Research Screening Prototype)."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "Request error."
        payload = ApiErrorResponse(
            status=exc.status_code,
            code=f"HTTP_{exc.status_code}",
            message=detail,
            detail=detail,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        message = "Request validation failed."
        if exc.errors():
            first = exc.errors()[0]
            loc = ".".join(str(part) for part in first.get("loc", []))
            msg = first.get("msg", message)
            message = f"{loc}: {msg}" if loc else msg
        payload = ApiErrorResponse(
            status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code="VALIDATION_ERROR",
            message=message,
            detail=message,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", type(exc).__name__)
        detail = "An internal server error occurred."
        payload = ApiErrorResponse(
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="INTERNAL_SERVER_ERROR",
            message=detail,
            detail=detail,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    app.include_router(health_router, prefix="/api/v1")
    app.include_router(history_router, prefix="/api/v1")
    app.include_router(reports_router, prefix="/api/v1")
    app.include_router(screening_router, prefix="/api/v1")
    return app


app = create_app()
