from datetime import datetime, timezone
import math
import re
from typing import Any, Optional

from fastapi import HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import DESCENDING
from pymongo.errors import PyMongoError

from app.schemas.screening import (
    DRClassificationResult,
    GradCamResult,
    LesionClassKey,
    LesionClassSummary,
    LesionSegmentationResult,
    PaginatedScreeningsResponse,
    ScreeningImages,
    ScreeningListItem,
    ScreeningRecord,
)

LESION_KEYS: tuple[LesionClassKey, ...] = (
    "microaneurysms",
    "hemorrhages",
    "hard_exudates",
    "soft_exudates",
)


def _format_iso(value: Any) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    if isinstance(value, str):
        return value
    return datetime.now(timezone.utc).isoformat()


def _asset_url(screening_id: str, asset_type: str, path_value: Optional[str]) -> Optional[str]:
    if not path_value:
        return None
    return f"/api/v1/screenings/{screening_id}/assets/{asset_type}"


class ScreeningRepository:
    """Async MongoDB repository for retinal screening documents."""

    def __init__(self, db: Optional[AsyncIOMotorDatabase]) -> None:
        self.db = db

    def _collection(self):
        if self.db is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database service is currently unavailable.",
            )
        return self.db["screenings"]

    async def create(self, document: dict[str, Any]) -> dict[str, Any]:
        col = self._collection()
        try:
            await col.insert_one(document)
            return document
        except PyMongoError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Failed to persist screening record ({type(exc).__name__}).",
            ) from exc

    async def get_raw_by_id(self, screening_id: str) -> Optional[dict[str, Any]]:
        col = self._collection()
        try:
            return await col.find_one({"screening_id": screening_id})
        except PyMongoError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Failed to query screening record ({type(exc).__name__}).",
            ) from exc

    async def update_fields(self, screening_id: str, updates: dict[str, Any]) -> None:
        col = self._collection()
        updates["updated_at"] = datetime.now(timezone.utc)
        try:
            await col.update_one({"screening_id": screening_id}, {"$set": updates})
        except PyMongoError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Failed to update screening record ({type(exc).__name__}).",
            ) from exc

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
        col = self._collection()
        query: dict[str, Any] = {}

        if search and search.strip():
            escaped = re.escape(search.strip())
            query["$or"] = [
                {"screening_id": {"$regex": escaped, "$options": "i"}},
                {"image_metadata.original_filename": {"$regex": escaped, "$options": "i"}},
            ]

        if grade is not None:
            query["severity_grade"] = grade

        if processing_status:
            query["processing_status"] = processing_status

        if date_from or date_to:
            date_filter: dict[str, Any] = {}
            if date_from:
                date_filter["$gte"] = date_from
            if date_to:
                date_filter["$lte"] = date_to
            query["created_at"] = date_filter

        try:
            total = await col.count_documents(query)
            total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
            skip = (page - 1) * page_size

            cursor = (
                col.find(query)
                .sort("created_at", DESCENDING)
                .skip(skip)
                .limit(page_size)
            )
            docs = await cursor.to_list(length=page_size)

            # Global distributions for dashboard charts and KPIs
            grade_dist = {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0}
            grade_agg = col.aggregate(
                [
                    {"$match": {"severity_grade": {"$in": [0, 1, 2, 3, 4]}}},
                    {"$group": {"_id": "$severity_grade", "count": {"$sum": 1}}},
                ]
            )
            async for row in grade_agg:
                key = str(row["_id"])
                if key in grade_dist:
                    grade_dist[key] = int(row["count"])

            status_counts = {"queued": 0, "processing": 0, "completed": 0, "failed": 0}
            status_agg = col.aggregate(
                [{"$group": {"_id": "$processing_status", "count": {"$sum": 1}}}]
            )
            async for row in status_agg:
                key = row["_id"]
                if key in status_counts:
                    status_counts[key] = int(row["count"])

        except PyMongoError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Failed to retrieve screening history ({type(exc).__name__}).",
            ) from exc

        items = [self.to_list_item(doc) for doc in docs]
        return PaginatedScreeningsResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            grade_distribution=grade_dist,
            status_counts=status_counts,
        )

    @staticmethod
    def to_list_item(doc: dict[str, Any]) -> ScreeningListItem:
        sid = doc["screening_id"]
        viz = doc.get("visualization_paths") or {}
        return ScreeningListItem(
            screening_id=sid,
            created_at=_format_iso(doc.get("created_at")),
            status=doc.get("processing_status", "queued"),
            image_quality=doc.get("image_quality", "unavailable"),
            predicted_grade=doc.get("severity_grade"),
            severity_label=doc.get("severity_label"),
            dr_present=doc.get("dr_present"),
            model_version=doc.get("model_version"),
            thumbnail_url=_asset_url(sid, "thumbnail", viz.get("thumbnail_path")),
            is_sample_data=False,
        )

    @staticmethod
    def to_screening_record(doc: dict[str, Any]) -> ScreeningRecord:
        sid = doc["screening_id"]
        viz = doc.get("visualization_paths") or {}
        meta = doc.get("image_metadata") or {}

        classification = None
        if doc.get("severity_grade") is not None:
            classification = DRClassificationResult(
                predicted_grade=doc.get("severity_grade"),
                severity_label=doc.get("severity_label"),
                dr_present=doc.get("dr_present"),
                grade_probabilities=doc.get("class_probabilities"),
                confidence=doc.get("confidence"),
                uncertainty=doc.get("uncertainty"),
                model_version=doc.get("classification_model_version") or doc.get("model_version"),
            )

        lesion_seg = None
        lesion_raw = doc.get("lesion_results")
        if isinstance(lesion_raw, dict):
            classes: dict[LesionClassKey, LesionClassSummary] = {}
            raw_classes = lesion_raw.get("classes") or {}
            for key in LESION_KEYS:
                entry = raw_classes.get(key) or {}
                mask_path = viz.get(f"{key}_mask_path")
                available = bool(entry.get("available") and mask_path)
                classes[key] = LesionClassSummary(
                    lesion_class=key,
                    available=available,
                    detected=entry.get("detected"),
                    coverage_percent=entry.get("coverage_percent"),
                    mask_url=_asset_url(sid, key, mask_path) if available else None,
                )
            lesion_seg = LesionSegmentationResult(
                model_version=lesion_raw.get("model_version"),
                combined_overlay_url=_asset_url(
                    sid, "combined_overlay", viz.get("combined_overlay_path")
                ),
                classes=classes,
            )

        grad_cam = None
        grad_raw = doc.get("gradcam_metadata")
        if isinstance(grad_raw, dict) or doc.get("gradcam_path"):
            grad_raw = grad_raw or {}
            heatmap_path = doc.get("gradcam_path")
            overlay_path = viz.get("gradcam_overlay_path")
            available = bool(grad_raw.get("available") and (heatmap_path or overlay_path))
            grad_cam = GradCamResult(
                available=available,
                heatmap_url=_asset_url(sid, "gradcam_heatmap", heatmap_path) if available else None,
                overlay_url=_asset_url(sid, "gradcam_overlay", overlay_path) if available else None,
                target_layer=grad_raw.get("target_layer"),
                target_class=grad_raw.get("target_class"),
                model_version=grad_raw.get("model_version"),
                unavailable_reason=grad_raw.get("unavailable_reason"),
            )

        return ScreeningRecord(
            screening_id=sid,
            created_at=_format_iso(doc.get("created_at")),
            updated_at=_format_iso(doc.get("updated_at")),
            status=doc.get("processing_status", "queued"),
            status_message=doc.get("status_message"),
            error_message=doc.get("error_message"),
            image_filename=meta.get("original_filename"),
            image_quality=doc.get("image_quality", "unavailable"),
            image_quality_notes=doc.get("image_quality_notes"),
            images=ScreeningImages(
                original_url=_asset_url(sid, "original", doc.get("uploaded_image_path")),
                thumbnail_url=_asset_url(sid, "thumbnail", viz.get("thumbnail_path")),
                width=meta.get("width"),
                height=meta.get("height"),
            ),
            classification=classification,
            lesion_segmentation=lesion_seg,
            grad_cam=grad_cam,
            model_version=doc.get("model_version"),
            processing_duration_seconds=doc.get("processing_duration_seconds"),
            is_sample_data=False,
        )
