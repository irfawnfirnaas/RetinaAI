from dataclasses import dataclass, field
import logging
from pathlib import Path
import time
from typing import Any, Dict, Optional

from PIL import Image, ImageOps

from app.core.config import Settings
from app.models.model_loader import ModelLoader
from app.models.unet import LESION_CLASS_CHANNELS
from app.services.image_service import ImageService
from app.services.visualization_service import VisualizationService

logger = logging.getLogger(__name__)


@dataclass
class InferenceOutcome:
    success: bool
    error_message: Optional[str] = None
    severity_grade: Optional[int] = None
    severity_label: Optional[str] = None
    dr_present: Optional[bool] = None
    class_probabilities: Optional[Dict[str, float]] = None
    confidence: Optional[float] = None
    uncertainty: Optional[float] = None
    classification_model_version: Optional[str] = None
    lesion_results: Optional[Dict[str, Any]] = None
    visualization_paths: Dict[str, Optional[str]] = field(default_factory=dict)
    gradcam_path: Optional[str] = None
    gradcam_metadata: Optional[Dict[str, Any]] = None
    model_version: Optional[str] = None
    processing_duration_seconds: Optional[float] = None


class PredictionService:
    """Orchestrates DR classification, lesion segmentation, and Grad-CAM explainability."""

    def __init__(self, settings: Settings, loader: ModelLoader) -> None:
        self.settings = settings
        self.loader = loader
        self.viz_service = VisualizationService(settings)

    def run_screening_inference(
        self, screening_id: str, image_path: Path
    ) -> InferenceOutcome:
        """
        Execute PyTorch EfficientNet-B3 classification, U-Net lesion segmentation,
        and Grad-CAM explainability when trained weights are loaded.
        Never fabricates predictions when model weights are missing or unloaded.
        """
        t_start = time.perf_counter()
        if not self.loader.efficientnet_loaded or self.loader.efficientnet is None:
            return InferenceOutcome(
                success=False,
                error_message=(
                    "DR classification model weights are not loaded on the server. "
                    "Configure trained EfficientNet-B3 weights to enable inference."
                ),
            )

        with Image.open(image_path) as img:
            orig_size = ImageOps.exif_transpose(img).size  # (width, height)

        cls_version = self.loader.efficientnet_model_version or self.settings.model_version
        unet_version = self.loader.unet_model_version or self.settings.model_version

        cls_input = ImageService.preprocess_for_model(image_path, target_size=(300, 300))
        cls_out = self.loader.efficientnet.predict(cls_input)

        viz_paths: Dict[str, Optional[str]] = {}
        gradcam_heatmap_rel: Optional[str] = None
        gradcam_meta: Dict[str, Any] = {
            "available": False,
            "target_layer": self.settings.gradcam_target_layer,
            "target_class": cls_out.predicted_grade,
            "model_version": cls_version,
            "unavailable_reason": "Grad-CAM generator unavailable.",
        }

        # 1. Grad-CAM Explainability for EfficientNet-B3
        if self.loader.gradcam_ready and self.loader.gradcam is not None:
            try:
                cam_map = self.loader.gradcam.generate(
                    cls_input,
                    target_class=cls_out.predicted_grade,
                    output_size=orig_size,
                )
                gradcam_heatmap_rel, gradcam_overlay_rel = (
                    self.viz_service.save_gradcam_visualizations(
                        screening_id, image_path, cam_map
                    )
                )
                del cam_map
                viz_paths["gradcam_overlay_path"] = gradcam_overlay_rel
                gradcam_meta = {
                    "available": True,
                    "target_layer": self.loader.gradcam.target_layer_name,
                    "target_class": cls_out.predicted_grade,
                    "model_version": cls_version,
                    "unavailable_reason": None,
                }
            except Exception as exc:
                logger.warning(
                    "Grad-CAM generation failed for %s: %s",
                    screening_id,
                    type(exc).__name__,
                )
                gradcam_meta["unavailable_reason"] = (
                    f"Grad-CAM generation failed ({type(exc).__name__})."
                )

        # 2. U-Net Retinal Lesion Segmentation (gracefully reports Unavailable if weights absent)
        if self.loader.unet_loaded and self.loader.unet is not None:
            try:
                seg_size = self.loader.unet.input_size or (512, 512)
                seg_input = ImageService.preprocess_for_model(
                    image_path, target_size=seg_size
                )
                masks = self.loader.unet.predict_masks(
                    seg_input,
                    output_size=orig_size,
                    threshold=self.loader.unet.default_threshold,
                )
                lesion_rel_paths, class_summaries = self.viz_service.save_lesion_overlays(
                    screening_id, masks
                )
                del seg_input, masks
                viz_paths.update(lesion_rel_paths)
                lesion_results = {
                    "model_version": unet_version,
                    "classes": class_summaries,
                }
            except Exception as exc:
                logger.warning(
                    "U-Net segmentation failed for %s: %s",
                    screening_id,
                    type(exc).__name__,
                )
                lesion_results = {
                    "model_version": unet_version,
                    "classes": {
                        k: {"lesion_class": k, "available": False, "detected": None}
                        for k in LESION_CLASS_CHANNELS
                    },
                }
        else:
            lesion_results = {
                "model_version": None,
                "classes": {
                    k: {"lesion_class": k, "available": False, "detected": None}
                    for k in LESION_CLASS_CHANNELS
                },
            }

        combined_version = (
            f"{cls_version} | {unet_version}"
            if self.loader.unet_loaded and cls_version != unet_version
            else cls_version
        )
        duration_sec = round(time.perf_counter() - t_start, 3)

        return InferenceOutcome(
            success=True,
            severity_grade=cls_out.predicted_grade,
            severity_label=cls_out.severity_label,
            dr_present=cls_out.dr_present,
            class_probabilities=cls_out.grade_probabilities,
            confidence=cls_out.confidence,
            uncertainty=cls_out.uncertainty,
            classification_model_version=cls_version,
            lesion_results=lesion_results,
            visualization_paths=viz_paths,
            gradcam_path=gradcam_heatmap_rel,
            gradcam_metadata=gradcam_meta,
            model_version=combined_version,
            processing_duration_seconds=duration_sec,
        )

    def generate_gradcam_for_class(
        self,
        screening_id: str,
        image_path: Path,
        target_class: int,
    ) -> Dict[str, Any]:
        """Generate a Grad-CAM heatmap & overlay for a user-selected DR class (0..4)."""
        if not self.loader.gradcam_ready or self.loader.gradcam is None:
            return {
                "available": False,
                "target_layer": self.settings.gradcam_target_layer,
                "target_class": target_class,
                "model_version": self.loader.efficientnet_model_version or self.settings.model_version,
                "unavailable_reason": "Grad-CAM is unavailable because EfficientNet-B3 weights are not loaded.",
            }

        with Image.open(image_path) as img:
            orig_size = ImageOps.exif_transpose(img).size

        cls_input = ImageService.preprocess_for_model(image_path, target_size=(300, 300))
        cam_map = self.loader.gradcam.generate(
            cls_input,
            target_class=target_class,
            output_size=orig_size,
        )
        heatmap_rel, overlay_rel = self.viz_service.save_gradcam_visualizations(
            screening_id,
            image_path,
            cam_map,
            filename_prefix=f"c{target_class}",
        )
        del cls_input, cam_map

        cls_version = self.loader.efficientnet_model_version or self.settings.model_version
        return {
            "available": True,
            "heatmap_rel": heatmap_rel,
            "overlay_rel": overlay_rel,
            "target_layer": self.loader.gradcam.target_layer_name,
            "target_class": target_class,
            "model_version": cls_version,
            "unavailable_reason": None,
        }
