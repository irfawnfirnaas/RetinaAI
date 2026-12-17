"""
Standalone unified ML inference pipeline for RetinaAI.

Coordinates EfficientNet-B3 classification, ResNet34-UNet 4-class lesion segmentation,
and Grad-CAM explainability without requiring FastAPI, MongoDB, or Google Drive.
"""

from pathlib import Path
import time
from typing import Any, Dict, Optional, Union

from PIL import Image

from ml.inference.classification_inference import EfficientNetInferencePipeline
from ml.inference.gradcam import GradCamExplainer
from ml.inference.segmentation_inference import UNetSegmentationPipeline


class RetinaAIUnifiedPipeline:
    """Loads classification and/or segmentation models once and runs full image analysis."""

    def __init__(
        self,
        *,
        efficientnet_weights_path: Optional[Union[str, Path]] = None,
        unet_weights_path: Optional[Union[str, Path]] = None,
        unet_encoder_name: str = "resnet34",
        unet_threshold: float = 0.5,
        gradcam_target_layer: str = "conv_head",
        device: str = "auto",
        classification_model_version: str = "efficientnet-b3-v1.0.0",
        segmentation_model_version: str = "unet-resnet34-v1.0.0",
    ) -> None:
        self.classifier: Optional[EfficientNetInferencePipeline] = None
        self.gradcam: Optional[GradCamExplainer] = None
        self.segmentor: Optional[UNetSegmentationPipeline] = None

        if efficientnet_weights_path and Path(efficientnet_weights_path).is_file():
            self.classifier = EfficientNetInferencePipeline(
                weights_path=efficientnet_weights_path,
                device=device,
                model_version=classification_model_version,
            )
            self.gradcam = GradCamExplainer(
                model=self.classifier.model,
                target_layer_name=gradcam_target_layer,
                device=self.classifier.device,
                model_version=classification_model_version,
            )

        if unet_weights_path and Path(unet_weights_path).is_file():
            self.segmentor = UNetSegmentationPipeline(
                weights_path=unet_weights_path,
                encoder_name=unet_encoder_name,
                threshold=unet_threshold,
                device=device,
                model_version=segmentation_model_version,
            )

    def predict(
        self,
        image: Union[str, Path, Image.Image],
        *,
        gradcam_target_class: Optional[int] = None,
        output_dir: Optional[Union[str, Path]] = None,
        prefix: str = "",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                pil_img = img.copy()
        else:
            pil_img = image

        classification_out: Dict[str, Any]
        gradcam_out: Dict[str, Any]
        segmentation_out: Dict[str, Any]

        if self.classifier is not None:
            classification_out = {
                "available": True,
                **self.classifier.predict_image(pil_img),
            }
        else:
            classification_out = {
                "available": False,
                "unavailable_reason": "EfficientNet-B3 weights not loaded.",
            }

        if self.gradcam is not None and classification_out.get("available"):
            target = (
                classification_out["predicted_grade"]
                if gradcam_target_class is None
                else int(gradcam_target_class)
            )
            cam_res = self.gradcam.explain_pil(pil_img, target_class=target)
            saved_cam = (
                self.gradcam.save_outputs(cam_res, output_dir, prefix=prefix)
                if output_dir is not None
                else {}
            )
            gradcam_out = {
                "available": True,
                "target_class": cam_res["target_class"],
                "target_label": cam_res["target_label"],
                "target_layer": cam_res["target_layer"],
                "model_version": cam_res["model_version"],
                "heatmap_array": cam_res["heatmap_array"],
                **saved_cam,
            }
        else:
            gradcam_out = {
                "available": False,
                "unavailable_reason": "Grad-CAM requires loaded EfficientNet-B3 weights.",
            }

        if self.segmentor is not None:
            seg_res = self.segmentor.predict_pil(pil_img)
            saved_seg = (
                self.segmentor.save_visualizations(seg_res, output_dir, prefix=prefix)
                if output_dir is not None
                else {}
            )
            segmentation_out = {
                "available": True,
                "model_version": seg_res["model_version"],
                "encoder_name": seg_res["encoder_name"],
                "lesion_summary": seg_res["lesion_summary"],
                "binary_masks": seg_res["binary_masks"],
                **saved_seg,
            }
        else:
            segmentation_out = {
                "available": False,
                "unavailable_reason": "U-Net segmentation weights not loaded.",
            }

        return {
            "classification": classification_out,
            "grad_cam": gradcam_out,
            "lesion_segmentation": segmentation_out,
            "processing_duration_seconds": round(time.perf_counter() - t0, 3),
        }
