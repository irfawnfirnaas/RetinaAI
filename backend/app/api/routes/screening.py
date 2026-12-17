from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, UploadFile, status
from fastapi.responses import FileResponse

from app.api.dependencies import get_screening_service
from app.schemas.screening import CreateScreeningResponse, GradCamResult, ScreeningRecord
from app.services.screening_service import ScreeningService

router = APIRouter(prefix="/screenings", tags=["screenings"])


@router.post(
    "",
    response_model=CreateScreeningResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_screening(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    service: ScreeningService = Depends(get_screening_service),
) -> CreateScreeningResponse:
    return await service.submit_screening(file, background_tasks)


@router.get("/{screening_id}", response_model=ScreeningRecord)
async def get_screening_by_id(
    screening_id: str,
    service: ScreeningService = Depends(get_screening_service),
) -> ScreeningRecord:
    return await service.get_screening(screening_id)


@router.get("/{screening_id}/gradcam", response_model=GradCamResult)
async def get_class_gradcam(
    screening_id: str,
    target_class: Optional[int] = Query(default=None, ge=0, le=4),
    service: ScreeningService = Depends(get_screening_service),
) -> GradCamResult:
    return await service.generate_class_gradcam(screening_id, target_class=target_class)


@router.get("/{screening_id}/assets/{asset_type}")
async def get_screening_asset(
    screening_id: str,
    asset_type: str,
    service: ScreeningService = Depends(get_screening_service),
) -> FileResponse:
    asset_path = await service.resolve_asset_path(screening_id, asset_type)
    media_type = "image/jpeg" if asset_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return FileResponse(path=asset_path, media_type=media_type)
