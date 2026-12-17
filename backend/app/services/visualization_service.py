from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageOps

from app.core.config import Settings
from app.core.security import safe_resolve_storage_path

# Consistent legend colors matching frontend tokens
LESION_RGBA_COLORS: Dict[str, Tuple[int, int, int, int]] = {
    "microaneurysms": (239, 68, 68, 190),   # Red (#EF4444)
    "hemorrhages": (249, 115, 22, 190),     # Orange (#F97316)
    "hard_exudates": (234, 179, 8, 190),    # Yellow (#EAB308)
    "soft_exudates": (6, 182, 212, 190),    # Cyan (#06B6D4)
}


def _jet_colormap(norm_map: np.ndarray) -> np.ndarray:
    """Map [0, 1] float32 array (H, W) into an RGB uint8 jet heatmap without extra libs."""
    x = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1) * 255.0
    return rgb.astype(np.uint8)


class VisualizationService:
    """Renders transparent lesion overlays and Grad-CAM heatmaps into secure storage."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def save_lesion_overlays(
        self,
        screening_id: str,
        masks: Dict[str, np.ndarray],
    ) -> Tuple[Dict[str, str], Dict[str, dict]]:
        """
        Save transparent RGBA PNGs for each lesion class plus combined_overlay.png.
        Uses fast lossless PNG compression (compress_level=1) to cut high-res I/O latency.
        """
        viz_dir = safe_resolve_storage_path(
            self.settings.resolved_storage_dir, "visualizations", screening_id
        )
        viz_dir.mkdir(parents=True, exist_ok=True)

        rel_paths: Dict[str, str] = {}
        class_summaries: Dict[str, dict] = {}
        combined_rgba: np.ndarray | None = None

        for class_name, binary_mask in masks.items():
            rgba_color = LESION_RGBA_COLORS.get(class_name, (255, 255, 255, 180))
            h, w = binary_mask.shape
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            positive = binary_mask > 0
            rgba[positive] = rgba_color

            if combined_rgba is None:
                combined_rgba = rgba.copy()
            else:
                combined_rgba[positive] = rgba_color

            filename = f"{class_name}_mask.png"
            out_path = safe_resolve_storage_path(viz_dir, filename)
            Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG", compress_level=1)
            del rgba

            rel_paths[f"{class_name}_mask_path"] = f"visualizations/{screening_id}/{filename}"

            pixel_count = int(positive.sum())
            total_pixels = max(1, h * w)
            coverage = round((pixel_count / total_pixels) * 100.0, 4)

            class_summaries[class_name] = {
                "lesion_class": class_name,
                "available": True,
                "detected": pixel_count > 0,
                "coverage_percent": coverage,
            }

        if combined_rgba is not None:
            combined_path = safe_resolve_storage_path(viz_dir, "combined_overlay.png")
            Image.fromarray(combined_rgba, mode="RGBA").save(
                combined_path, format="PNG", compress_level=1
            )
            del combined_rgba
            rel_paths["combined_overlay_path"] = (
                f"visualizations/{screening_id}/combined_overlay.png"
            )

        return rel_paths, class_summaries

    def save_gradcam_visualizations(
        self,
        screening_id: str,
        original_image_path: Path,
        cam_map: np.ndarray,
        alpha: float = 0.45,
        filename_prefix: str = "",
    ) -> Tuple[str, str]:
        """Save standalone RGBA Grad-CAM heatmap and blended original+Grad-CAM overlay PNG."""
        viz_dir = safe_resolve_storage_path(
            self.settings.resolved_storage_dir, "visualizations", screening_id
        )
        viz_dir.mkdir(parents=True, exist_ok=True)

        heat_rgb = _jet_colormap(cam_map)
        heat_alpha = (np.clip(cam_map, 0.0, 1.0) * 210.0).astype(np.uint8)
        heat_rgba = np.dstack([heat_rgb, heat_alpha])

        tag = f"{filename_prefix}_" if filename_prefix else ""
        heatmap_name = f"gradcam_{tag}heatmap.png"
        overlay_name = f"gradcam_{tag}overlay.png"

        heatmap_path = safe_resolve_storage_path(viz_dir, heatmap_name)
        Image.fromarray(heat_rgba, mode="RGBA").save(heatmap_path, format="PNG", compress_level=1)
        del heat_rgba, heat_alpha

        with Image.open(original_image_path) as orig:
            orig_rgb = np.asarray(ImageOps.exif_transpose(orig).convert("RGB"), dtype=np.float32)

        blended = (1.0 - alpha) * orig_rgb + alpha * heat_rgb.astype(np.float32)
        blended_uint8 = np.clip(blended, 0, 255).astype(np.uint8)
        overlay_path = safe_resolve_storage_path(viz_dir, overlay_name)
        Image.fromarray(blended_uint8, mode="RGB").save(
            overlay_path, format="PNG", compress_level=1
        )
        del orig_rgb, heat_rgb, blended, blended_uint8

        return (
            f"visualizations/{screening_id}/{heatmap_name}",
            f"visualizations/{screening_id}/{overlay_name}",
        )
