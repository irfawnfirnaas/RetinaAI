from fastapi import Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.config import Settings, get_settings
from app.database.mongodb import mongo_manager
from app.database.repositories.screening_repository import ScreeningRepository
from app.models.model_loader import ModelLoader, model_loader
from app.services.image_service import ImageService
from app.services.prediction_service import PredictionService
from app.services.report_service import ReportService
from app.services.screening_service import ScreeningService


def get_app_settings() -> Settings:
    return get_settings()


def get_database() -> AsyncIOMotorDatabase | None:
    return mongo_manager.db


def get_model_loader() -> ModelLoader:
    return model_loader


def get_settings_dep(settings: Settings = Depends(get_app_settings)) -> Settings:
    return settings


def get_screening_repository(
    db: AsyncIOMotorDatabase | None = Depends(get_database),
) -> ScreeningRepository:
    return ScreeningRepository(db)


def get_image_service(
    settings: Settings = Depends(get_settings_dep),
) -> ImageService:
    return ImageService(settings)


def get_prediction_service(
    settings: Settings = Depends(get_settings_dep),
    loader: ModelLoader = Depends(get_model_loader),
) -> PredictionService:
    return PredictionService(settings, loader)


def get_screening_service(
    settings: Settings = Depends(get_settings_dep),
    repository: ScreeningRepository = Depends(get_screening_repository),
    image_service: ImageService = Depends(get_image_service),
    prediction_service: PredictionService = Depends(get_prediction_service),
) -> ScreeningService:
    return ScreeningService(settings, repository, image_service, prediction_service)


def get_report_service(
    settings: Settings = Depends(get_settings_dep),
    repository: ScreeningRepository = Depends(get_screening_repository),
) -> ReportService:
    return ReportService(settings, repository)
