from fastapi import APIRouter, Depends

from app.api.dependencies import get_model_loader, get_settings_dep
from app.core.config import Settings
from app.database.mongodb import mongo_manager
from app.models.model_loader import ModelLoader
from app.schemas.common import DatabaseHealthInfo, HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    settings: Settings = Depends(get_settings_dep),
    loader: ModelLoader = Depends(get_model_loader),
) -> HealthResponse:
    db_ok, db_msg = await mongo_manager.ping()
    db_info = DatabaseHealthInfo(
        status="connected" if db_ok else "disconnected",
        database=settings.mongodb_db_name,
        message=db_msg,
    )
    models_info = loader.get_health(settings)
    overall_status = "ok" if db_ok else "degraded"

    return HealthResponse(
        status=overall_status,
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        database=db_info,
        models=models_info,
    )
