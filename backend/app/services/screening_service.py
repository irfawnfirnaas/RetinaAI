import asyncio
from datetime import datetime, timezone
import logging
from typing import Optional

from fastapi import BackgroundTasks, HTTPException, UploadFile, status

from app.core.config import Settings
from app.core.security import generate_screening_id, safe_resolve_storage_path, validate_screening_id
from app.database.repositories.screening_repository import ScreeningRepository
from app.schemas.screening import CreateScreeningResponse, GradCamResult, ScreeningRecord
from app.services.image_service import ImageService
from app.services.prediction_service import PredictionService

logger = logging.getLogger(__name__)


class ScreeningService:
    """Coordinates image submission, persistence, background processing, and retrieval."""

    def __init__(
        self,
        settings: Settings,
        repository: ScreeningRepository,
        image_service: ImageService,
        prediction_service: PredictionService,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.image_service = image_service
        self.prediction_service = prediction_service

    async def submit_screening(
        self, file: UploadFile, background_tasks: BackgroundTasks
    ) -> CreateScreeningResponse:
        screening_id = generate_screening_id()
        stored = await self.image_service.validate_and_store(file, screening_id)
        now = datetime.now(timezone.utc)

        document = {
            "screening_id": screening_id,
            "uploaded_image_path": stored.relative_upload_path,
            "image_metadata": {
                "original_filename": stored.original_filename,
                "content_type": stored.content_type,
                "file_size_bytes": stored.file_size_bytes,
                "width": stored.width,
                "height": stored.height,
            },
            "image_quality": stored.quality,
            "image_quality_notes": stored.quality_notes,
            "processing_status": "queued",
            "status_message": "Image validated and queued for screening pipeline.",
            "severity_grade": None,
            "severity_label": None,
            "dr_present": None,
            "class_probabilities": None,
            "confidence": None,
            "uncertainty": None,
            "lesion_results": None,
            "visualization_paths": {
                "thumbnail_path": stored.relative_thumbnail_path,
            },
            "gradcam_path": None,
            "gradcam_metadata": None,
            "model_version": None,
            "error_message": None,
            "created_at": now,
            "updated_at": now,
        }

        await self.repository.create(document)
        background_tasks.add_task(self.process_screening, screening_id)

        return CreateScreeningResponse(
            screening_id=screening_id,
            status="queued",
            message="Retinal fundus image accepted and queued for processing.",
        )

    async def process_screening(self, screening_id: str) -> None:
        doc = await self.repository.get_raw_by_id(screening_id)
        if not doc:
            return

        try:
            await self.repository.update_fields(
                screening_id,
                {
                    "processing_status": "processing",
                    "status_message": "Running quality check and model inference pipeline…",
                },
            )

            if doc.get("image_quality") == "ungradable":
                await self.repository.update_fields(
                    screening_id,
                    {
                        "processing_status": "failed",
                        "status_message": None,
                        "error_message": doc.get("image_quality_notes")
                        or "Image failed automated quality check and is ungradable.",
                    },
                )
                return

            rel_path = doc.get("uploaded_image_path", "")
            parts = tuple(rel_path.split("/"))
            image_abs = safe_resolve_storage_path(
                self.settings.resolved_storage_dir, *parts
            )

            outcome = await asyncio.to_thread(
                self.prediction_service.run_screening_inference,
                screening_id,
                image_abs,
            )

            if not outcome.success:
                await self.repository.update_fields(
                    screening_id,
                    {
                        "processing_status": "failed",
                        "status_message": None,
                        "error_message": outcome.error_message
                        or "Model inference unavailable for this screening.",
                    },
                )
                return

            existing_viz = doc.get("visualization_paths") or {}
            merged_viz = {**existing_viz, **outcome.visualization_paths}

            await self.repository.update_fields(
                screening_id,
                {
                    "processing_status": "completed",
                    "status_message": "Screening inference complete.",
                    "error_message": None,
                    "severity_grade": outcome.severity_grade,
                    "severity_label": outcome.severity_label,
                    "dr_present": outcome.dr_present,
                    "class_probabilities": outcome.class_probabilities,
                    "confidence": outcome.confidence,
                    "uncertainty": outcome.uncertainty,
                    "classification_model_version": outcome.classification_model_version,
                    "lesion_results": outcome.lesion_results,
                    "visualization_paths": merged_viz,
                    "gradcam_path": outcome.gradcam_path,
                    "gradcam_metadata": outcome.gradcam_metadata,
                    "model_version": outcome.model_version,
                    "processing_duration_seconds": outcome.processing_duration_seconds,
                },
            )
        except Exception as exc:
            logger.exception(
                "Screening processing failed for %s: %s",
                screening_id,
                type(exc).__name__,
            )
            await self.repository.update_fields(
                screening_id,
                {
                    "processing_status": "failed",
                    "status_message": None,
                    "error_message": "An internal error occurred during screening processing.",
                },
            )

    async def get_screening(self, screening_id: str) -> ScreeningRecord:
        validate_screening_id(screening_id)
        doc = await self.repository.get_raw_by_id(screening_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Screening '{screening_id}' was not found.",
            )
        return self.repository.to_screening_record(doc)

    async def resolve_asset_path(self, screening_id: str, asset_type: str):
        validate_screening_id(screening_id)
        doc = await self.repository.get_raw_by_id(screening_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Screening '{screening_id}' was not found.",
            )

        viz = doc.get("visualization_paths") or {}
        asset_map = {
            "original": doc.get("uploaded_image_path"),
            "thumbnail": viz.get("thumbnail_path"),
            "microaneurysms": viz.get("microaneurysms_mask_path"),
            "hemorrhages": viz.get("hemorrhages_mask_path"),
            "hard_exudates": viz.get("hard_exudates_mask_path"),
            "soft_exudates": viz.get("soft_exudates_mask_path"),
            "combined_overlay": viz.get("combined_overlay_path"),
            "gradcam_heatmap": doc.get("gradcam_path"),
            "gradcam_overlay": viz.get("gradcam_overlay_path"),
        }
        for cls_idx in range(5):
            asset_map[f"gradcam_heatmap_c{cls_idx}"] = viz.get(f"gradcam_heatmap_c{cls_idx}_path")
            asset_map[f"gradcam_overlay_c{cls_idx}"] = viz.get(f"gradcam_overlay_c{cls_idx}_path")

        if asset_type not in asset_map:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Requested screening asset type is not recognized.",
            )

        rel_path = asset_map[asset_type]
        if not rel_path:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Requested screening asset is unavailable.",
            )

        abs_path = safe_resolve_storage_path(
            self.settings.resolved_storage_dir, *rel_path.split("/")
        )
        if not abs_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Requested screening asset file could not be located.",
            )
        return abs_path

    async def generate_class_gradcam(
        self, screening_id: str, target_class: Optional[int] = None
    ) -> GradCamResult:
        validate_screening_id(screening_id)
        doc = await self.repository.get_raw_by_id(screening_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Screening '{screening_id}' was not found.",
            )

        predicted_grade = doc.get("severity_grade")
        resolved_class = predicted_grade if target_class is None else int(target_class)
        if resolved_class is None or not 0 <= resolved_class <= 4:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Grad-CAM target class must be between 0 and 4.",
            )

        rel_path = doc.get("uploaded_image_path", "")
        if not rel_path:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Original image is unavailable for Grad-CAM generation.",
            )
        image_abs = safe_resolve_storage_path(
            self.settings.resolved_storage_dir, *rel_path.split("/")
        )
        if not image_abs.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Original image file could not be located.",
            )

        res = await asyncio.to_thread(
            self.prediction_service.generate_gradcam_for_class,
            screening_id,
            image_abs,
            resolved_class,
        )
        if not res.get("available"):
            return GradCamResult(
                available=False,
                target_layer=res.get("target_layer"),
                target_class=resolved_class,
                model_version=res.get("model_version"),
                unavailable_reason=res.get("unavailable_reason"),
            )

        existing_viz = doc.get("visualization_paths") or {}
        existing_viz[f"gradcam_heatmap_c{resolved_class}_path"] = res["heatmap_rel"]
        existing_viz[f"gradcam_overlay_c{resolved_class}_path"] = res["overlay_rel"]
        await self.repository.update_fields(
            screening_id,
            {"visualization_paths": existing_viz},
        )

        return GradCamResult(
            available=True,
            heatmap_url=f"/api/v1/screenings/{screening_id}/assets/gradcam_heatmap_c{resolved_class}",
            overlay_url=f"/api/v1/screenings/{screening_id}/assets/gradcam_overlay_c{resolved_class}",
            target_layer=res.get("target_layer"),
            target_class=resolved_class,
            model_version=res.get("model_version"),
            unavailable_reason=None,
        )
