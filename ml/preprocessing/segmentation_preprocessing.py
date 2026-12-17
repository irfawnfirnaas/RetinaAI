"""
IDRiD segmentation dataset inspection, train/val splitting, SSD pre-caching,
synchronized image-mask augmentation, and deterministic preprocessing.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

from ml.architectures.unet import LESION_CLASS_CHANNELS
from ml.preprocessing.preprocessing import IMAGENET_MEAN, IMAGENET_STD

SEGMENTATION_INPUT_SIZE: Tuple[int, int] = (512, 512)  # (width, height) matches backend prediction_service

# Official IDRiD subfolder name candidates and filename suffixes for the 4 lesion classes
IDRID_LESION_SPECS: Dict[str, Dict[str, Any]] = {
    "microaneurysms": {
        "folder_candidates": ("1. Microaneurysms", "Microaneurysms"),
        "suffixes": ("_MA.tif", "_MA.png", "_MA.tiff"),
    },
    "hemorrhages": {
        "folder_candidates": ("2. Haemorrhages", "2. Hemorrhages", "Haemorrhages", "Hemorrhages"),
        "suffixes": ("_HE.tif", "_HE.png", "_HE.tiff"),
    },
    "hard_exudates": {
        "folder_candidates": ("3. Hard Exudates", "Hard Exudates"),
        "suffixes": ("_EX.tif", "_EX.png", "_EX.tiff"),
    },
    "soft_exudates": {
        "folder_candidates": ("4. Soft Exudates", "Soft Exudates"),
        "suffixes": ("_SE.tif", "_SE.png", "_SE.tiff"),
    },
}

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def get_segmentation_preprocessing_config(
    input_size: Tuple[int, int] = SEGMENTATION_INPUT_SIZE,
) -> Dict[str, Any]:
    return {
        "input_size": list(input_size),
        "color_space": "RGB",
        "image_interpolation": "BILINEAR",
        "mask_interpolation": "NEAREST",
        "rescale": "1/255.0",
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "tensor_layout": "NCHW",
        "mask_channels": list(LESION_CLASS_CHANNELS),
        "mask_formulation": "multilabel_binary_4channel",
    }


def _find_lesion_dir(gt_split_dir: Path, candidates: Tuple[str, ...]) -> Optional[Path]:
    if not gt_split_dir.is_dir():
        return None
    for cand in candidates:
        p = gt_split_dir / cand
        if p.is_dir():
            return p
    return None


def _resolve_mask_file(
    lesion_dir: Optional[Path],
    image_stem: str,
    suffixes: Tuple[str, ...],
) -> Optional[Path]:
    if lesion_dir is None or not lesion_dir.is_dir():
        return None
    for sfx in suffixes:
        candidate = lesion_dir / f"{image_stem}{sfx}"
        if candidate.is_file():
            return candidate
        candidate_lower = lesion_dir / f"{image_stem}{sfx.lower()}"
        if candidate_lower.is_file():
            return candidate_lower
    return None


def inspect_idrid_segmentation_split(
    dataset_root: Path,
    split: str = "train",
    check_pixels: bool = True,
    max_workers: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Inspect either the official IDRiD Training Set (`a. Training Set`) or
    Testing Set (`b. Testing Set`) inside `A. Segmentation`.

    Returns:
      - DataFrame with columns:
        image_id, split, image_path, width, height,
        microaneurysms_path, hemorrhages_path, hard_exudates_path, soft_exudates_path,
        has_microaneurysms, has_hemorrhages, has_hard_exudates, has_soft_exudates
      - Structured audit dictionary with file counts, missing masks (treated as valid
        all-zero negative masks), corrupted files, dimension mismatches, overlap stats,
        and class pixel sparsity.
    """
    split_folder = "a. Training Set" if split == "train" else "b. Testing Set"
    images_dir = dataset_root / "1. Original Images" / split_folder
    gt_dir = dataset_root / "2. All Segmentation Groundtruths" / split_folder

    if not images_dir.is_dir():
        raise FileNotFoundError(f"IDRiD images directory not found: {images_dir}")
    if not gt_dir.is_dir():
        raise FileNotFoundError(f"IDRiD groundtruth directory not found: {gt_dir}")

    lesion_dirs = {
        cls_name: _find_lesion_dir(gt_dir, spec["folder_candidates"])
        for cls_name, spec in IDRID_LESION_SPECS.items()
    }
    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    def _inspect_one(img_path: Path) -> Tuple[str, Any]:
        stem = img_path.stem
        try:
            with Image.open(img_path) as probe:
                w, h = probe.size
                probe.verify()
        except (UnidentifiedImageError, OSError, ValueError):
            return ("corrupted_image", str(img_path))

        row: Dict[str, Any] = {
            "image_id": stem,
            "split": split,
            "image_path": str(img_path),
            "width": w,
            "height": h,
        }
        overlap_flag = False
        pixel_stats: Dict[str, int] = {}
        active_sum: Optional[np.ndarray] = None

        for cls_name in LESION_CLASS_CHANNELS:
            spec = IDRID_LESION_SPECS[cls_name]
            mask_path = _resolve_mask_file(lesion_dirs[cls_name], stem, spec["suffixes"])
            if mask_path is None:
                row[f"{cls_name}_path"] = ""
                row[f"has_{cls_name}"] = False
                pixel_stats[cls_name] = 0
                continue

            try:
                with Image.open(mask_path) as m_probe:
                    mw, mh = m_probe.size
                    if (mw, mh) != (w, h):
                        return ("dimension_mismatch", f"{mask_path.name}: {(mw, mh)} vs {(w, h)}")
                    if check_pixels:
                        mask_bin = (np.asarray(m_probe) > 0).astype(np.uint8)
                        pos_px = int(mask_bin.sum())
                        pixel_stats[cls_name] = pos_px
                        row[f"has_{cls_name}"] = pos_px > 0
                        active_sum = mask_bin if active_sum is None else (active_sum + mask_bin)
                    else:
                        pixel_stats[cls_name] = -1
                        row[f"has_{cls_name}"] = True
            except (UnidentifiedImageError, OSError, ValueError):
                return ("corrupted_mask", str(mask_path))

            row[f"{cls_name}_path"] = str(mask_path)

        if active_sum is not None and bool((active_sum > 1).any()):
            overlap_flag = True

        return ("valid", (row, overlap_flag, pixel_stats))

    worker_count = max_workers or min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        results = list(pool.map(_inspect_one, image_files))

    rows: List[Dict[str, Any]] = []
    corrupted_images: List[str] = []
    corrupted_masks: List[str] = []
    dimension_mismatches: List[str] = []
    overlapping_images = 0
    total_pixels_sum = 0
    cls_pixel_totals = {cls_name: 0 for cls_name in LESION_CLASS_CHANNELS}

    for status, payload in results:
        if status == "valid":
            row, overlap_flag, pixel_stats = payload
            rows.append(row)
            if overlap_flag:
                overlapping_images += 1
            total_pixels_sum += int(row["width"]) * int(row["height"])
            for cls_name in LESION_CLASS_CHANNELS:
                cls_pixel_totals[cls_name] += max(0, pixel_stats[cls_name])
        elif status == "corrupted_image":
            corrupted_images.append(payload)
        elif status == "corrupted_mask":
            corrupted_masks.append(payload)
        elif status == "dimension_mismatch":
            dimension_mismatches.append(payload)

    df = pd.DataFrame(rows)
    present_file_counts = {
        cls_name: int((df[f"{cls_name}_path"].astype(str) != "").sum()) if not df.empty else 0
        for cls_name in LESION_CLASS_CHANNELS
    }
    absent_negative_counts = {
        cls_name: int(len(df) - present_file_counts[cls_name])
        for cls_name in LESION_CLASS_CHANNELS
    }
    pixel_percent = {
        cls_name: round((cls_pixel_totals[cls_name] / max(1, total_pixels_sum)) * 100.0, 5)
        for cls_name in LESION_CLASS_CHANNELS
    } if check_pixels else {}

    report: Dict[str, Any] = {
        "split": split,
        "dataset_root": str(dataset_root),
        "total_images_found": len(image_files),
        "valid_images": len(df),
        "corrupted_images": corrupted_images,
        "corrupted_masks": corrupted_masks,
        "dimension_mismatches": dimension_mismatches,
        "lesion_mask_files_present": present_file_counts,
        "absent_masks_treated_as_zero": absent_negative_counts,
        "overlapping_lesion_images": overlapping_images if check_pixels else None,
        "lesion_pixel_percent": pixel_percent,
    }
    return df, report


def create_segmentation_train_val_split(
    train_full_df: pd.DataFrame,
    val_ratio: float = 0.20,
    seed: int = 42,
    output_dir: Optional[Path] = None,
    test_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the official IDRiD Training Set (`54` images) into train and validation subsets,
    stratified primarily on Soft Exudates (`has_soft_exudates`) because it is the only
    lesion absent from ~half of IDRiD images. Official `b. Testing Set` remains untouched.
    """
    if len(train_full_df) < 5:
        raise ValueError(f"Need at least 5 images to split, got {len(train_full_df)}.")

    strat_key = train_full_df["has_soft_exudates"].astype(int).astype(str)
    if strat_key.nunique() >= 2 and min(strat_key.value_counts()) >= 2:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=val_ratio, random_state=seed
        )
        train_idx, val_idx = next(splitter.split(train_full_df, strat_key))
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train_full_df))
        n_val = max(1, int(round(len(train_full_df) * val_ratio)))
        val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_df = train_full_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_full_df.iloc[val_idx].reset_index(drop=True)

    assert set(train_df["image_id"]).isdisjoint(set(val_df["image_id"])), (
        "Data leakage detected between train and val splits."
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(output_dir / "train_split.csv", index=False)
        val_df.to_csv(output_dir / "val_split.csv", index=False)
        if test_df is not None:
            test_df.to_csv(output_dir / "test_split.csv", index=False)

    return train_df, val_df


def load_multilabel_mask_array(
    row: Dict[str, Any] | pd.Series,
    target_size: Tuple[int, int],
) -> np.ndarray:
    """
    Load 4 lesion masks for one sample as float32 numpy array `(4, H, W)` in {0.0, 1.0}.
    Uses STRICT `Image.Resampling.NEAREST` interpolation for mask resizing and creates
    all-zero planes when a lesion annotation file is absent (valid negative sample).
    """
    out_w, out_h = target_size
    masks = np.zeros((len(LESION_CLASS_CHANNELS), out_h, out_w), dtype=np.float32)

    for idx, cls_name in enumerate(LESION_CLASS_CHANNELS):
        raw_path = str(row.get(f"{cls_name}_path", "") or "").strip()
        if not raw_path:
            continue
        p = Path(raw_path)
        if not p.is_file():
            continue
        with Image.open(p) as m_img:
            if m_img.size != (out_w, out_h):
                m_img = m_img.resize((out_w, out_h), Image.Resampling.NEAREST)
            arr = np.asarray(m_img)
            if arr.ndim == 3:
                arr = arr.max(axis=-1)
            masks[idx] = (arr > 0).astype(np.float32)

    return masks


def precache_segmentation_split(
    df: pd.DataFrame,
    cache_dir: Path,
    target_size: Tuple[int, int] = SEGMENTATION_INPUT_SIZE,
    max_workers: Optional[int] = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    Pre-resize high-res IDRiD fundus images (`BILINEAR`) and 4-channel binary masks
    (`NEAREST`) onto fast local SSD storage (`image.png` + `mask.npz`) so Colab
    epochs do not repeatedly decode 4288x2848 images + 4 TIFF masks from Drive.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_out_dir = cache_dir / "images"
    mask_out_dir = cache_dir / "masks"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    mask_out_dir.mkdir(parents=True, exist_ok=True)

    work_df = df.reset_index(drop=True).copy()
    records = work_df.to_dict(orient="records")

    def _process_one(row: Dict[str, Any]) -> Tuple[str, str]:
        img_id = str(row["image_id"])
        dst_img = img_out_dir / f"{img_id}.png"
        dst_mask = mask_out_dir / f"{img_id}.npz"

        if not dst_img.is_file():
            with Image.open(row["image_path"]) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                if rgb.size != target_size:
                    rgb = rgb.resize(target_size, Image.Resampling.BILINEAR)
                rgb.save(dst_img, format="PNG")

        if not dst_mask.is_file():
            mask_arr = load_multilabel_mask_array(row, target_size=target_size)
            np.savez_compressed(dst_mask, masks=mask_arr.astype(np.uint8))

        return str(dst_img), str(dst_mask)

    worker_count = max_workers or min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        it = pool.map(_process_one, records)
        if show_progress and len(records) > 10:
            it = tqdm(it, total=len(records), desc=f"Pre-caching {cache_dir.name}")
        cached = list(it)

    work_df["cached_image_path"] = [c[0] for c in cached]
    work_df["cached_mask_path"] = [c[1] for c in cached]
    return work_df


class JointSegmentationTransform:
    """
    Synchronized image-and-mask geometric + image-only photometric transform.
    Guarantees identical spatial flips, 90-deg rotations, and mild affine warps
    using BILINEAR interpolation for images and NEAREST interpolation for masks.
    """

    def __init__(
        self,
        input_size: Tuple[int, int] = SEGMENTATION_INPUT_SIZE,
        is_train: bool = True,
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        self.input_size = input_size  # (width, height)
        self.is_train = is_train
        self.mean = mean
        self.std = std
        self.color_jitter = (
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)
            if is_train
            else None
        )

    def __call__(
        self,
        rgb_image: Image.Image,
        mask_chw: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out_w, out_h = self.input_size

        if rgb_image.size != (out_w, out_h):
            rgb_image = rgb_image.resize((out_w, out_h), Image.Resampling.BILINEAR)

        # Ensure mask spatial size matches (out_h, out_w) via NEAREST only
        if mask_chw.shape[-2:] != (out_h, out_w):
            mask_tensor_tmp = torch.from_numpy(mask_chw.astype(np.float32)).unsqueeze(0)
            mask_tensor_tmp = torch.nn.functional.interpolate(
                mask_tensor_tmp, size=(out_h, out_w), mode="nearest"
            )
            mask_tensor = mask_tensor_tmp.squeeze(0)
        else:
            mask_tensor = torch.from_numpy(mask_chw.astype(np.float32))

        if self.is_train:
            if random.random() < 0.5:
                rgb_image = TF.hflip(rgb_image)
                mask_tensor = TF.hflip(mask_tensor)
            if random.random() < 0.5:
                rgb_image = TF.vflip(rgb_image)
                mask_tensor = TF.vflip(mask_tensor)

            k_rot = random.randint(0, 3)
            if k_rot > 0:
                angle_90 = float(k_rot * 90)
                rgb_image = TF.rotate(
                    rgb_image,
                    angle=angle_90,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                )
                mask_tensor = TF.rotate(
                    mask_tensor,
                    angle=angle_90,
                    interpolation=transforms.InterpolationMode.NEAREST,
                )

            if random.random() < 0.65:
                angle = random.uniform(-15.0, 15.0)
                scale = random.uniform(0.92, 1.08)
                tx = random.uniform(-0.04 * out_w, 0.04 * out_w)
                ty = random.uniform(-0.04 * out_h, 0.04 * out_h)
                rgb_image = TF.affine(
                    rgb_image,
                    angle=angle,
                    translate=[tx, ty],
                    scale=scale,
                    shear=[0.0, 0.0],
                    interpolation=transforms.InterpolationMode.BILINEAR,
                    fill=0,
                )
                mask_tensor = TF.affine(
                    mask_tensor,
                    angle=angle,
                    translate=[tx, ty],
                    scale=scale,
                    shear=[0.0, 0.0],
                    interpolation=transforms.InterpolationMode.NEAREST,
                    fill=0,
                )

            if self.color_jitter is not None:
                rgb_image = self.color_jitter(rgb_image)

        img_tensor = TF.to_tensor(rgb_image)
        img_tensor = TF.normalize(img_tensor, mean=list(self.mean), std=list(self.std))
        # Clamp strictly binary {0.0, 1.0}
        mask_tensor = (mask_tensor > 0.5).to(dtype=torch.float32)
        return img_tensor, mask_tensor


class RetinalSegmentationDataset(Dataset):
    """PyTorch Dataset pairing fundus RGB images with 4-channel binary lesion masks."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        input_size: Tuple[int, int] = SEGMENTATION_INPUT_SIZE,
        transform: Optional[JointSegmentationTransform] = None,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.input_size = input_size
        self.transform = transform or JointSegmentationTransform(
            input_size=input_size, is_train=False
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        cached_img = str(row.get("cached_image_path", "") or "").strip()
        cached_mask = str(row.get("cached_mask_path", "") or "").strip()

        img_path = Path(cached_img) if cached_img and Path(cached_img).is_file() else Path(row["image_path"])
        with Image.open(img_path) as im:
            rgb_image = ImageOps.exif_transpose(im).convert("RGB")

        if cached_mask and Path(cached_mask).is_file():
            with np.load(cached_mask) as npz:
                mask_chw = npz["masks"].astype(np.float32)
        else:
            mask_chw = load_multilabel_mask_array(row, target_size=self.input_size)

        return self.transform(rgb_image, mask_chw)


def preprocess_segmentation_pil(
    image: Image.Image,
    input_size: Tuple[int, int] = SEGMENTATION_INPUT_SIZE,
) -> np.ndarray:
    """
    Deterministic preprocessing matching FastAPI ImageService.preprocess_for_model(..., target_size=(512, 512)).
    Returns NCHW float32 array of shape (1, 3, H, W).
    """
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized = rgb.resize(input_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    normalized = (arr - mean) / std
    return np.transpose(normalized, (2, 0, 1))[None, ...]


def preprocess_segmentation_file(
    image_path: Union[str, Path],
    input_size: Tuple[int, int] = SEGMENTATION_INPUT_SIZE,
) -> np.ndarray:
    with Image.open(image_path) as img:
        return preprocess_segmentation_pil(img, input_size=input_size)
