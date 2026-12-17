from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response

from app.api.dependencies import get_report_service
from app.schemas.screening import ScreeningReport
from app.services.report_service import ReportService

router = APIRouter(prefix="/screenings", tags=["reports"])


@router.get("/{screening_id}/report")
async def get_screening_report(
    screening_id: str,
    format: Literal["json", "pdf"] = Query(default="json"),
    service: ReportService = Depends(get_report_service),
):
    if format == "pdf":
        pdf_bytes = await service.generate_pdf_bytes(screening_id)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="RetinaAI_Report_{screening_id}.pdf"'
            },
        )
    return await service.get_report_payload(screening_id)


@router.get("/{screening_id}/report/pdf")
async def download_screening_report_pdf(
    screening_id: str,
    service: ReportService = Depends(get_report_service),
) -> Response:
    pdf_bytes = await service.generate_pdf_bytes(screening_id)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="RetinaAI_Report_{screening_id}.pdf"'
        },
    )
