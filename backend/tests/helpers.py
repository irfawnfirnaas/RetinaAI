from datetime import datetime
import math
from typing import Any, Optional

from fastapi import HTTPException, status

from app.core.config import Settings
from app.database.repositories.screening_repository import ScreeningRepository
from app.schemas.screening import PaginatedScreeningsResponse


class InMemoryScreeningRepository(ScreeningRepository):
    """Isolated test-only repository mimicking MongoDB ScreeningRepository behavior."""

    def __init__(self) -> None:
        super().__init__(db=None)
        self.docs: dict[str, dict[str, Any]] = {}

    async def create(self, document: dict[str, Any]) -> dict[str, Any]:
        self.docs[document["screening_id"]] = dict(document)
        return document

    async def get_raw_by_id(self, screening_id: str) -> Optional[dict[str, Any]]:
        doc = self.docs.get(screening_id)
        return dict(doc) if doc else None

    async def update_fields(self, screening_id: str, updates: dict[str, Any]) -> None:
        if screening_id not in self.docs:
            return
        self.docs[screening_id].update(updates)

    async def list_paginated(
        self,
        *,
        page: int = 1,
        page_size: int = 10,
        search: Optional[str] = None,
        grade: Optional[int] = None,
        processing_status: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
    ) -> PaginatedScreeningsResponse:
        all_docs = sorted(
            self.docs.values(),
            key=lambda d: d["created_at"],
            reverse=True,
        )

        grade_dist = {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0}
        status_counts = {"queued": 0, "processing": 0, "completed": 0, "failed": 0}
        for d in all_docs:
            st = d.get("processing_status")
            if st in status_counts:
                status_counts[st] += 1
            sg = d.get("severity_grade")
            if sg is not None and str(sg) in grade_dist:
                grade_dist[str(sg)] += 1

        filtered = []
        search_lower = search.strip().lower() if search else ""
        for d in all_docs:
            if search_lower:
                sid = d["screening_id"].lower()
                fname = (d.get("image_metadata") or {}).get("original_filename", "").lower()
                if search_lower not in sid and search_lower not in fname:
                    continue
            if grade is not None and d.get("severity_grade") != grade:
                continue
            if processing_status and d.get("processing_status") != processing_status:
                continue
            if date_from and d["created_at"] < date_from:
                continue
            if date_to and d["created_at"] > date_to:
                continue
            filtered.append(d)

        total = len(filtered)
        total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
        start = (page - 1) * page_size
        page_docs = filtered[start : start + page_size]

        return PaginatedScreeningsResponse(
            items=[self.to_list_item(d) for d in page_docs],
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            grade_distribution=grade_dist,
            status_counts=status_counts,
        )


def make_test_settings(tmp_path) -> Settings:
    return Settings(
        storage_dir=tmp_path / "storage",
        max_upload_size_mb=1,
        efficientnet_weights_path=tmp_path / "missing_eff.pth",
        unet_weights_path=tmp_path / "missing_unet.pth",
    )
