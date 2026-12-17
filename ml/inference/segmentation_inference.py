"""
Standalone inference interface for RetinaAI 4-class retinal lesion segmentation.

Designed so it can be run directly in evaluation scripts, notebooks, or integrated
into the FastAPI backend later without requiring Google Drive or Colab dependencies.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from ml.architectures.unet import (
    LESION_CLASS_CHANNELS,
    LESION_DISPLAY_NAMES,
    PretrainedEncoderUNet,
    build_pretrained_unet,
    load_strict_unet_state_dict,
)
from ml.evaluation.segmentation_metrics import (
    build_lesion_overlay_rgb,
    render_rgba_lesion_layers,
)
from ml.preprocessing.segmentation_preprocessing import (
    SEGMENTATION_INPUT_SIZE,
    preprocess_segmentation_pil,
)


class UNetSegmentationPipeline:
    """Reusable inference wrapper around PretrainedEncoderUNet (4 lesion channels)."""

    def __init__(
        self,
        weights_path: Union[str, Path],
        encoder_name: str = "resnet34",
        input_size: Tuple[int, int] = SEGMENTATION_INPUT_SIZE,
        threshold: float = 0.5,
        device: str = "auto",
        model_version: str = "unet-resnet34-v1.0.0",
    ) -> None:
        self.weights_path = Path(weights_path)
        self.encoder_name = encoder_name
        self.input_size = input_size
        self.threshold = threshold
        self.model_version = model_version

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif device == "cuda" and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        model: PretrainedEncoderUNet = build_pretrained_unet(
            encoder_name=self.encoder_name,
            pretrained=False,
            num_classes=len(LESION_CLASS_CHANNELS),
        )
        self.model = load_strict_unet_state_dict(
            model, self.weights_path, device=self.device
        )

    @torch.no_grad()
    def predict_pil(
        self,
        image: Image.Image,
        threshold: Optional[float] = None,
        return_probability_maps: bool = True,
    ) -> Dict[str, Any]:
        """
        Run 4-class lesion segmentation on a PIL Image and resize probability maps back
        to the original image resolution `(width, height)`.
        """
        active_thresh = self.threshold if threshold is None else float(threshold)
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        orig_w, orig_h = rgb.size

        input_np = preprocess_segmentation_pil(rgb, input_size=self.input_size)
        tensor = torch.from_numpy(input_np).to(self.device, dtype=torch.float32)

        logits = self.model(tensor)
        probs = torch.sigmoid(logits)
        resized_probs = F.interpolate(
            probs,
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )
        prob_chw = resized_probs.squeeze(0).detach().cpu().numpy().astype(np.float32)

        binary_masks: Dict[str, np.ndarray] = {}
        lesion_summary: Dict[str, Dict[str, Any]] = {}
        total_pixels = max(1, orig_h * orig_w)

        for idx, cls_name in enumerate(LESION_CLASS_CHANNELS):
            mask = (prob_chw[idx] >= active_thresh).astype(np.uint8)
            binary_masks[cls_name] = mask
            pos_px = int(mask.sum())
            lesion_summary[cls_name] = {
                "lesion_class": cls_name,
                "display_name": LESION_DISPLAY_NAMES[cls_name],
                "available": True,
                "detected": pos_px > 0,
                "positive_pixels": pos_px,
                "coverage_percent": round((pos_px / total_pixels) * 100.0, 4),
                "max_probability": round(float(prob_chw[idx].max()), 4),
            }

        layers, combined_rgba = render_rgba_lesion_layers(binary_masks)
        mask_stack = np.stack([binary_masks[c] for c in LESION_CLASS_CHANNELS], axis=0)
        composite_rgb = build_lesion_overlay_rgb(np.asarray(rgb, dtype=np.uint8), mask_stack, alpha=0.55)

        result: Dict[str, Any] = {
            "model_version": self.model_version,
            "encoder_name": self.encoder_name,
            "threshold": active_thresh,
            "input_size": list(self.input_size),
            "original_size": [orig_w, orig_h],
            "lesion_summary": lesion_summary,
            "binary_masks": binary_masks,
            "rgba_layers": layers,
            "combined_rgba_overlay": combined_rgba,
            "composite_rgb_overlay": Image.fromarray(composite_rgb, mode="RGB"),
        }
        if return_probability_maps:
            result["probability_maps"] = prob_chw
        return result

    def predict_image(
        self,
        image_path: Union[str, Path],
        threshold: Optional[float] = None,
        return_probability_maps: bool = True,
    ) -> Dict[str, Any]:
        with Image.open(image_path) as img:
            return self.predict_pil(
                img,
                threshold=threshold,
                return_probability_maps=return_probability_maps,
            )

    def save_visualizations(
        self,
        prediction: Dict[str, Any],
        output_dir: Union[str, Path],
        prefix: str = "",
    ) -> Dict[str, str]:
        """Export individual transparent RGBA lesion overlays and combined overlay PNGs."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved: Dict[str, str] = {}

        tag = f"{prefix}_" if prefix else ""
        for cls_name, layer_img in prediction["rgba_layers"].items():
            p = out_dir / f"{tag}{cls_name}_mask.png"
            layer_img.save(p, format="PNG")
            saved[f"{cls_name}_mask_path"] = str(p)

        comb_path = out_dir / f"{tag}combined_overlay.png"
        prediction["combined_rgba_overlay"].save(comb_path, format="PNG")
        saved["combined_overlay_path"] = str(comb_path)

        comp_path = out_dir / f"{tag}composite_rgb_overlay.png"
        prediction["composite_rgb_overlay"].save(comp_path, format="PNG")
        saved["composite_rgb_overlay_path"] = str(comp_path)
        return saved
