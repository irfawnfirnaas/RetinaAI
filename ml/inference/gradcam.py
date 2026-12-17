"""
Standalone Grad-CAM explainability module for RetinaAI EfficientNet-B3 classification.

Grad-CAM visualizes spatial regions contributing to a classification logit for a
target DR severity class (0-4). It is a classification explanation technique, NOT
pixel-level lesion segmentation or clinical diagnostic proof.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.architectures.efficientnet import (
    DR_CLASS_MAPPING,
    GRADCAM_TARGET_LAYER,
    build_efficientnet_b3,
    load_strict_state_dict,
)
from ml.preprocessing.preprocessing import INPUT_SIZE, preprocess_pil_image


def resolve_gradcam_target_layer(
    model: nn.Module,
    target_layer_name: str = GRADCAM_TARGET_LAYER,
) -> nn.Module:
    """Resolve `conv_head` (or last Conv2d fallback) on EfficientNet-B3."""
    named = dict(model.named_modules())
    if target_layer_name in named:
        return named[target_layer_name]
    last_conv: Optional[nn.Module] = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("Unable to locate a convolutional layer for Grad-CAM.")
    return last_conv


def apply_jet_colormap(norm_map: np.ndarray) -> np.ndarray:
    """Convert normalized [0, 1] activation array (H, W) into uint8 RGB jet heatmap."""
    x = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


class GradCamExplainer:
    """Generates class-specific Grad-CAM heatmaps and overlays without altering model weights."""

    def __init__(
        self,
        model: nn.Module,
        target_layer_name: str = GRADCAM_TARGET_LAYER,
        input_size: Tuple[int, int] = INPUT_SIZE,
        device: str | torch.device = "cpu",
        model_version: str = "efficientnet-b3-v1.0.0",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.target_layer_name = target_layer_name
        self.target_layer = resolve_gradcam_target_layer(self.model, target_layer_name)
        self.input_size = input_size
        self.model_version = model_version

    @classmethod
    def from_weights(
        cls,
        weights_path: Union[str, Path],
        *,
        num_classes: int = 5,
        target_layer_name: str = GRADCAM_TARGET_LAYER,
        input_size: Tuple[int, int] = INPUT_SIZE,
        device: str = "auto",
        model_version: str = "efficientnet-b3-v1.0.0",
    ) -> "GradCamExplainer":
        resolved_device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        model = load_strict_state_dict(
            weights_path=Path(weights_path),
            num_classes=num_classes,
            device=resolved_device.type,
        )
        return cls(
            model=model,
            target_layer_name=target_layer_name,
            input_size=input_size,
            device=resolved_device,
            model_version=model_version,
        )

    def explain_pil(
        self,
        image: Image.Image,
        target_class: Optional[int] = None,
        overlay_alpha: float = 0.45,
    ) -> Dict[str, Any]:
        """
        Compute Grad-CAM heatmap for either predicted class (`target_class=None`)
        or a caller-selected DR severity grade (`0..4`).
        """
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        orig_w, orig_h = rgb.size
        input_np = preprocess_pil_image(rgb, target_size=self.input_size)

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def _fwd_hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            activations.append(out.detach())

        def _bwd_hook(_module: nn.Module, _grad_in: Any, grad_out: Tuple[torch.Tensor, ...]) -> None:
            if grad_out and grad_out[0] is not None:
                gradients.append(grad_out[0].detach())

        fwd_handle = self.target_layer.register_forward_hook(_fwd_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(_bwd_hook)

        # Ensure classifier weights are never altered during Grad-CAM
        prev_grad_flags = [p.requires_grad for p in self.model.parameters()]
        try:
            for p in self.model.parameters():
                p.requires_grad_(True)
            self.model.zero_grad(set_to_none=True)

            tensor = torch.from_numpy(input_np).to(self.device, dtype=torch.float32)
            tensor.requires_grad_(True)

            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
            predicted_grade = int(np.argmax(probs))

            selected_class = predicted_grade if target_class is None else int(target_class)
            if not 0 <= selected_class < logits.shape[1]:
                raise ValueError(
                    f"target_class={selected_class} out of range [0, {logits.shape[1] - 1}]."
                )

            score = logits[0, selected_class]
            score.backward()

            if not activations or not gradients:
                raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

            act = activations[0]
            grad = gradients[0]
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu(torch.sum(weights * act, dim=1, keepdim=True))
            cam_resized = F.interpolate(
                cam, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )
            cam_np = cam_resized.squeeze().detach().cpu().numpy().astype(np.float32)

            min_val = float(cam_np.min())
            max_val = float(cam_np.max())
            if max_val - min_val > 1e-8:
                cam_np = (cam_np - min_val) / (max_val - min_val)
            else:
                cam_np = np.zeros((orig_h, orig_w), dtype=np.float32)
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self.model.zero_grad(set_to_none=True)
            for p, flag in zip(self.model.parameters(), prev_grad_flags):
                p.requires_grad_(flag)

        heat_rgb = apply_jet_colormap(cam_np)
        heat_alpha = (np.clip(cam_np, 0.0, 1.0) * 210.0).astype(np.uint8)
        heatmap_rgba = Image.fromarray(np.dstack([heat_rgb, heat_alpha]), mode="RGBA")

        orig_rgb_f = np.asarray(rgb, dtype=np.float32)
        alpha = float(np.clip(overlay_alpha, 0.0, 1.0))
        blended = np.clip((1.0 - alpha) * orig_rgb_f + alpha * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        overlay_rgb = Image.fromarray(blended, mode="RGB")

        return {
            "predicted_grade": predicted_grade,
            "target_class": selected_class,
            "target_label": DR_CLASS_MAPPING.get(selected_class, f"Grade {selected_class}"),
            "target_layer": self.target_layer_name,
            "model_version": self.model_version,
            "original_size": [orig_w, orig_h],
            "grade_probabilities": {str(i): round(float(probs[i]), 6) for i in range(len(probs))},
            "heatmap_array": cam_np,
            "heatmap_rgba": heatmap_rgba,
            "overlay_rgb": overlay_rgb,
        }

    def explain_image(
        self,
        image_path: Union[str, Path],
        target_class: Optional[int] = None,
        overlay_alpha: float = 0.45,
    ) -> Dict[str, Any]:
        with Image.open(image_path) as img:
            return self.explain_pil(
                img, target_class=target_class, overlay_alpha=overlay_alpha
            )

    @staticmethod
    def save_outputs(
        result: Dict[str, Any],
        output_dir: Union[str, Path],
        prefix: str = "",
    ) -> Dict[str, str]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{prefix}_" if prefix else ""
        heatmap_path = out_dir / f"{tag}gradcam_heatmap.png"
        overlay_path = out_dir / f"{tag}gradcam_overlay.png"
        result["heatmap_rgba"].save(heatmap_path, format="PNG")
        result["overlay_rgb"].save(overlay_path, format="PNG")
        return {
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path),
        }
