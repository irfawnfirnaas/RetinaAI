from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Tuple

import numpy as np
from fastapi import HTTPException, UploadFile, status
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import Settings
from app.core.security import generate_safe_filename, safe_resolve_storage_path
from app.schemas.screening import ImageQualityStatus

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}


@dataclass
class StoredImageResult:
    relative_upload_path: str
    relative_thumbnail_path: str
    absolute_upload_path: Path
    original_filename: str
    content_type: str
    file_size_bytes: int
    width: int
    height: int
    quality: ImageQualityStatus
    quality_notes: str


class ImageService:
    """Validates, decodes, stores, assesses quality, and preprocesses retinal images."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def validate_and_store(
        self, upload_file: UploadFile, screening_id: str
    ) -> StoredImageResult:
        original_name = Path(upload_file.filename or "fundus.png").name
        ext = Path(original_name).suffix.lower()
        content_type = (upload_file.content_type or "").lower()

        if ext not in ALLOWED_EXTENSIONS and content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Unsupported file format. Please upload a JPG, JPEG, or PNG retinal fundus image.",
            )

        raw_bytes = await upload_file.read()
        file_size = len(raw_bytes)
        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image file is empty.",
            )

        if file_size > self.settings.max_upload_size_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File size exceeds the {self.settings.max_upload_size_mb} MB upload limit.",
            )

        # Decode safely with Pillow and verify image integrity
        try:
            with Image.open(BytesIO(raw_bytes)) as probe:
                detected_format = (probe.format or "").upper()
                if detected_format not in ALLOWED_PIL_FORMATS:
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail="Invalid image payload. Only valid JPEG or PNG images are accepted.",
                    )
                probe.verify()

            with Image.open(BytesIO(raw_bytes)) as img:
                rgb_img = ImageOps.exif_transpose(img).convert("RGB")
                width, height = rgb_img.size
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file appears corrupted or is not a valid retinal image.",
            ) from exc

        safe_ext = "jpg" if detected_format == "JPEG" else "png"
        safe_name = generate_safe_filename(safe_ext)
        upload_abs = safe_resolve_storage_path(
            self.settings.resolved_storage_dir, "uploads", safe_name
        )
        upload_abs.parent.mkdir(parents=True, exist_ok=True)
        # Preserve original quality without unnecessary lossy recompression
        if detected_format == "PNG":
            rgb_img.save(upload_abs, format="PNG")
        else:
            rgb_img.save(upload_abs, format="JPEG", quality=95, subsampling=0)

        # Generate lightweight thumbnail for list views
        thumb_name = f"{screening_id}_thumb.jpg"
        thumb_abs = safe_resolve_storage_path(
            self.settings.resolved_storage_dir, "thumbnails", thumb_name
        )
        thumb_abs.parent.mkdir(parents=True, exist_ok=True)
        thumb_copy = rgb_img.copy()
        thumb_copy.thumbnail((320, 320), Image.Resampling.LANCZOS)
        thumb_copy.save(thumb_abs, format="JPEG", quality=85)

        quality, quality_notes = self.assess_image_quality(rgb_img)

        return StoredImageResult(
            relative_upload_path=f"uploads/{safe_name}",
            relative_thumbnail_path=f"thumbnails/{thumb_name}",
            absolute_upload_path=upload_abs,
            original_filename=original_name[:180],
            content_type="image/jpeg" if safe_ext == "jpg" else "image/png",
            file_size_bytes=file_size,
            width=width,
            height=height,
            quality=quality,
            quality_notes=quality_notes,
        )

    @staticmethod
    def assess_image_quality(rgb_img: Image.Image) -> Tuple[ImageQualityStatus, str]:
        """Heuristic technical gradability assessment (resolution, FOV brightness, contrast/sharpness)."""
        width, height = rgb_img.size
        if width < 224 or height < 224:
            return (
                "ungradable",
                f"Image resolution ({width}x{height}) is below minimum 224x224 pixels.",
            )

        gray = np.asarray(rgb_img.convert("L").resize((512, 512)), dtype=np.float32)
        fov_mask = gray > 10.0
        has_fov = bool(fov_mask.mean() > 0.10)
        fg_pixels = gray[fov_mask] if has_fov else gray.ravel()

        mean_luma = float(fg_pixels.mean())
        fg_std = float(fg_pixels.std())

        dx = np.abs(np.diff(gray, axis=1))
        dy = np.abs(np.diff(gray, axis=0))
        if has_fov:
            dx_fg = dx[fov_mask[:, 1:] & fov_mask[:, :-1]]
            dy_fg = dy[fov_mask[1:, :] & fov_mask[:-1, :]]
            edge_x = float(dx_fg.mean()) if dx_fg.size > 0 else float(dx.mean())
            edge_y = float(dy_fg.mean()) if dy_fg.size > 0 else float(dy.mean())
            edge_energy = (edge_x + edge_y) / 2.0
        else:
            edge_energy = float((dx.mean() + dy.mean()) / 2.0)

        if mean_luma < 12.0 or mean_luma > 245.0:
            return (
                "ungradable",
                "Severe under-exposure or over-exposure prevents reliable retinal inspection.",
            )

        if edge_energy < 0.35 and fg_std < 3.5:
            return (
                "ungradable",
                "Excessive blur or uniform flat frame detected; retinal structures unclear.",
            )

        if width < 384 or height < 384 or mean_luma < 45.0 or edge_energy < 1.2:
            return (
                "borderline",
                "Acceptable for research review with mild resolution, illumination, or sharpness limitations.",
            )

        return (
            "acceptable",
            "Resolution, illumination, and structural contrast meet screening requirements.",
        )

    @staticmethod
    def preprocess_for_model(
        image_path: Path, target_size: Tuple[int, int] = (300, 300)
    ) -> np.ndarray:
        """Resize to model input dimensions and apply ImageNet RGB normalization (NCHW)."""
        with Image.open(image_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB").resize(
                target_size, Image.Resampling.BILINEAR
            )
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (arr - mean) / std
        return np.transpose(normalized, (2, 0, 1))[None, ...]  # (1, 3, H, W)
