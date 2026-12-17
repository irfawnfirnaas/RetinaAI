from typing import Dict, Literal, Optional

from pydantic import BaseModel, Field

DRGrade = Literal[0, 1, 2, 3, 4]
ProcessingStatus = Literal["queued", "processing", "completed", "failed"]
ImageQualityStatus = Literal["acceptable", "borderline", "ungradable", "unavailable"]
LesionClassKey = Literal[
    "microaneurysms",
    "hemorrhages",
    "hard_exudates",
    "soft_exudates",
]


class DRClassificationResult(BaseModel):
    predicted_grade: Optional[DRGrade] = None
    severity_label: Optional[str] = None
    dr_present: Optional[bool] = None
    grade_probabilities: Optional[Dict[str, float]] = None
    confidence: Optional[float] = None
    uncertainty: Optional[float] = None
    model_version: Optional[str] = None


class LesionClassSummary(BaseModel):
    lesion_class: LesionClassKey
    available: bool = False
    detected: Optional[bool] = None
    coverage_percent: Optional[float] = None
    mask_url: Optional[str] = None


class LesionSegmentationResult(BaseModel):
    model_version: Optional[str] = None
    combined_overlay_url: Optional[str] = None
    classes: Dict[LesionClassKey, LesionClassSummary]


class GradCamResult(BaseModel):
    available: bool = False
    heatmap_url: Optional[str] = None
    overlay_url: Optional[str] = None
    target_layer: Optional[str] = None
    target_class: Optional[DRGrade] = None
    model_version: Optional[str] = None
    unavailable_reason: Optional[str] = None


class ScreeningImages(BaseModel):
    original_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None


class ScreeningRecord(BaseModel):
    screening_id: str
    created_at: str
    updated_at: str
    status: ProcessingStatus
    status_message: Optional[str] = None
    error_message: Optional[str] = None
    image_filename: Optional[str] = None
    image_quality: ImageQualityStatus
    image_quality_notes: Optional[str] = None
    images: ScreeningImages
    classification: Optional[DRClassificationResult] = None
    lesion_segmentation: Optional[LesionSegmentationResult] = None
    grad_cam: Optional[GradCamResult] = None
    model_version: Optional[str] = None
    processing_duration_seconds: Optional[float] = None
    is_sample_data: bool = False


class ScreeningListItem(BaseModel):
    screening_id: str
    created_at: str
    status: ProcessingStatus
    image_quality: ImageQualityStatus
    predicted_grade: Optional[DRGrade] = None
    severity_label: Optional[str] = None
    dr_present: Optional[bool] = None
    model_version: Optional[str] = None
    thumbnail_url: Optional[str] = None
    is_sample_data: bool = False


class PaginatedScreeningsResponse(BaseModel):
    items: list[ScreeningListItem]
    total: int
    page: int
    page_size: int
    total_pages: int
    grade_distribution: Dict[str, int] = Field(
        default_factory=lambda: {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0}
    )
    status_counts: Dict[ProcessingStatus, int] = Field(
        default_factory=lambda: {
            "queued": 0,
            "processing": 0,
            "completed": 0,
            "failed": 0,
        }
    )


class CreateScreeningResponse(BaseModel):
    screening_id: str
    status: ProcessingStatus
    message: Optional[str] = None


class ScreeningReport(BaseModel):
    report_id: str
    screening_id: str
    generated_at: str
    screening_date: str
    image_quality: ImageQualityStatus
    image_quality_notes: Optional[str] = None
    model_version: Optional[str] = None
    classification: Optional[DRClassificationResult] = None
    lesion_segmentation: Optional[LesionSegmentationResult] = None
    grad_cam: Optional[GradCamResult] = None
    original_image_url: Optional[str] = None
    disclaimer: str
    download_pdf_url: Optional[str] = None
    is_sample_data: bool = False
