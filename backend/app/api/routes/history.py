from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_screening_repository
from app.database.repositories.screening_repository import ScreeningRepository
from app.schemas.screening import PaginatedScreeningsResponse, ProcessingStatus

router = APIRouter(prefix="/screenings", tags=["history"])


@router.get("", response_model=PaginatedScreeningsResponse)
async def list_screenings(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    search: Optional[str] = Query(default=None),
    grade: Optional[int] = Query(default=None, ge=0, le=4),
    status: Optional[ProcessingStatus] = Query(default=None),
    date_from: Optional[datetime] = Query(default=None),
    date_to: Optional[datetime] = Query(default=None),
    repository: ScreeningRepository = Depends(get_screening_repository),
) -> PaginatedScreeningsResponse:
    return await repository.list_paginated(
        page=page,
        page_size=page_size,
        search=search,
        grade=grade,
        processing_status=status,
        date_from=date_from,
        date_to=date_to,
    )
