"""
Standalone RetinaAI classification preprocessing module.

Kept free of training-only dependencies so it can be exported alongside
`efficientnet_b3_best.pth` and reproduced identically in the FastAPI backend.
"""

from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
from PIL import Image, ImageOps

INPUT_SIZE: Tuple[int, int] = (300, 300)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_preprocessing_config() -> Dict[str, object]:
    return {
        "input_size": list(INPUT_SIZE),
        "color_space": "RGB",
        "interpolation": "BILINEAR",
        "rescale": "1/255.0",
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "tensor_layout": "NCHW",
    }


def preprocess_pil_image(
    image: Image.Image,
    target_size: Tuple[int, int] = INPUT_SIZE,
) -> np.ndarray:
    """
    Convert a PIL Image to EXIF-oriented RGB, resize with BILINEAR,
    normalize with ImageNet mean/std, and return NCHW float32 array (1, 3, H, W).
    Matches `backend/app/services/image_service.py::ImageService.preprocess_for_model`.
    """
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized = rgb.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    normalized = (arr - mean) / std
    return np.transpose(normalized, (2, 0, 1))[None, ...]


def preprocess_image_file(
    image_path: Union[str, Path],
    target_size: Tuple[int, int] = INPUT_SIZE,
) -> np.ndarray:
    """Load an image file from disk and apply deterministic validation/inference preprocessing."""
    with Image.open(image_path) as img:
        return preprocess_pil_image(img, target_size=target_size)
