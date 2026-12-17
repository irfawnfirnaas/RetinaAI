from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.model_selection import (
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedShuffleSplit,
)
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from ml.preprocessing.preprocessing import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def resolve_image_path(
    image_dir: Path,
    image_id: str,
    extensions: Tuple[str, ...] = SUPPORTED_EXTENSIONS,
) -> Optional[Path]:
    """Resolve an image stem or filename inside `image_dir` across common extensions."""
    direct = image_dir / str(image_id)
    if direct.is_file():
        return direct
    stem = Path(str(image_id)).stem
    for ext in extensions:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
        candidate_upper = image_dir / f"{stem}{ext.upper()}"
        if candidate_upper.is_file():
            return candidate_upper
    return None


def compute_file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_image_index(image_dir: Path) -> Dict[str, Path]:
    """Scan image_dir once into a stem/filename lookup map (avoids N*10 stat calls)."""
    index: Dict[str, Path] = {}
    supported = {ext.lower() for ext in SUPPORTED_EXTENSIONS}
    for entry in image_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() in supported:
            index[entry.name] = entry
            index.setdefault(entry.stem, entry)
    return index


def _inspect_single_row(
    task: Tuple[str, int, Optional[str], Optional[Path], bool],
) -> Tuple[str, Any]:
    raw_id, label, patient_id, img_path, check_duplicates = task
    if img_path is None:
        return ("missing", raw_id)

    try:
        raw_bytes = img_path.read_bytes()
        with Image.open(BytesIO(raw_bytes)) as probe:
            width, height = probe.size
            probe.verify()
        file_hash = hashlib.md5(raw_bytes).hexdigest() if check_duplicates else ""
    except (UnidentifiedImageError, OSError, ValueError):
        return ("corrupted", str(img_path))

    return (
        "valid",
        {
            "image_id": raw_id,
            "image_path": str(img_path),
            "label": label,
            "width": width,
            "height": height,
            "md5": file_hash,
            "patient_id": patient_id,
        },
    )


def inspect_classification_dataset(
    csv_path: Path,
    image_dir: Path,
    id_col: Optional[str] = None,
    label_col: Optional[str] = None,
    patient_col: Optional[str] = None,
    check_duplicates: bool = True,
    max_workers: Optional[int] = None,
    show_progress: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load classification CSV, match images via single directory scan, verify readability
    and optional MD5 hashes in parallel, and compute grade distribution stats.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Classification CSV not found: {csv_path}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    raw_df = pd.read_csv(csv_path)
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    # Auto-detect standard APTOS / IDRiD columns if not explicitly provided
    if id_col is None:
        for candidate in ("id_code", "Image name", "image", "image_id", "filename"):
            if candidate in raw_df.columns:
                id_col = candidate
                break
    if label_col is None:
        for candidate in ("diagnosis", "Retinopathy grade", "label", "grade", "level"):
            if candidate in raw_df.columns:
                label_col = candidate
                break

    if id_col is None or label_col is None:
        raise ValueError(
            f"Could not infer image ID and label columns from CSV columns: {list(raw_df.columns)}"
        )

    image_index = _build_image_index(image_dir)
    tasks: List[Tuple[str, int, Optional[str], Optional[Path], bool]] = []

    for _, row in raw_df.iterrows():
        raw_id = str(row[id_col]).strip()
        raw_label = row[label_col]
        if pd.isna(raw_label):
            continue
        label = int(raw_label)
        if label not in (0, 1, 2, 3, 4):
            continue

        img_path = image_index.get(raw_id) or image_index.get(Path(raw_id).stem)
        patient_id = (
            str(row[patient_col]).strip()
            if patient_col and patient_col in raw_df.columns and not pd.isna(row[patient_col])
            else None
        )
        tasks.append((raw_id, label, patient_id, img_path, check_duplicates))

    workers = max_workers or min(8, max(2, (os.cpu_count() or 4)))
    valid_rows: List[Dict[str, Any]] = []
    missing_ids: List[str] = []
    corrupted_files: List[str] = []
    duplicate_groups: Dict[str, List[str]] = {}
    seen_hashes: Dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        iterator = pool.map(_inspect_single_row, tasks, chunksize=32)
        if show_progress and len(tasks) > 100:
            iterator = tqdm(iterator, total=len(tasks), desc="Auditing images")
        for status_tag, payload in iterator:
            if status_tag == "missing":
                missing_ids.append(payload)
            elif status_tag == "corrupted":
                corrupted_files.append(payload)
            else:
                file_hash = payload["md5"]
                if check_duplicates and file_hash:
                    if file_hash in seen_hashes:
                        duplicate_groups.setdefault(
                            file_hash, [seen_hashes[file_hash]]
                        ).append(payload["image_id"])
                    else:
                        seen_hashes[file_hash] = payload["image_id"]
                valid_rows.append(payload)

    clean_df = pd.DataFrame(valid_rows)
    grade_counts = (
        clean_df["label"].value_counts().sort_index().to_dict()
        if not clean_df.empty
        else {}
    )

    report: Dict[str, Any] = {
        "csv_path": str(csv_path),
        "image_dir": str(image_dir),
        "id_column": id_col,
        "label_column": label_col,
        "total_csv_rows": int(len(raw_df)),
        "valid_images": int(len(clean_df)),
        "missing_images_count": int(len(missing_ids)),
        "corrupted_images_count": int(len(corrupted_files)),
        "duplicate_hash_groups_count": int(len(duplicate_groups)),
        "grade_distribution": {int(k): int(v) for k, v in grade_counts.items()},
        "missing_sample": missing_ids[:10],
        "corrupted_sample": corrupted_files[:10],
        "duplicate_groups_sample": list(duplicate_groups.values())[:10],
    }
    return clean_df, report


def create_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    output_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create reproducible 70/15/15 stratified splits with zero overlap.

    If `patient_id` (non-null) or duplicate `md5` groups exist, groups identical/same-patient
    images together before splitting to prevent data leakage.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-4):
        raise ValueError("Split ratios must sum to 1.0.")

    work_df = df.reset_index(drop=True).copy()

    # Determine grouping key: explicit patient_id if available, otherwise md5 hash (if computed)
    has_patient = (
        "patient_id" in work_df.columns
        and work_df["patient_id"].notna().all()
        and work_df["patient_id"].nunique() < len(work_df)
    )
    has_md5_dups = (
        "md5" in work_df.columns
        and work_df["md5"].astype(bool).all()
        and work_df["md5"].nunique() < len(work_df)
    )

    if has_patient or has_md5_dups:
        group_col = "patient_id" if has_patient else "md5"
        groups = work_df[group_col].values
        y = work_df["label"].values

        # ~70% train vs ~30% temp via StratifiedGroupKFold when enough groups exist
        n_splits_outer = max(2, round(1.0 / (val_ratio + test_ratio)))
        sgkf_outer = StratifiedGroupKFold(
            n_splits=n_splits_outer, shuffle=True, random_state=seed
        )
        train_idx, temp_idx = next(sgkf_outer.split(work_df, y, groups))
        train_df = work_df.iloc[train_idx].reset_index(drop=True)
        temp_df = work_df.iloc[temp_idx].reset_index(drop=True)

        sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
        val_sub_idx, test_sub_idx = next(
            sgkf_inner.split(temp_df, temp_df["label"].values, temp_df[group_col].values)
        )
        val_df = temp_df.iloc[val_sub_idx].reset_index(drop=True)
        test_df = temp_df.iloc[test_sub_idx].reset_index(drop=True)
    else:
        y = work_df["label"].values
        outer_split = StratifiedShuffleSplit(
            n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed
        )
        train_idx, temp_idx = next(outer_split.split(work_df, y))
        train_df = work_df.iloc[train_idx].reset_index(drop=True)
        temp_df = work_df.iloc[temp_idx].reset_index(drop=True)

        rel_test_ratio = test_ratio / (val_ratio + test_ratio)
        _, temp_counts = np.unique(temp_df["label"].values, return_counts=True)
        if np.min(temp_counts) >= 2:
            inner_split = StratifiedShuffleSplit(
                n_splits=1, test_size=rel_test_ratio, random_state=seed
            )
            val_sub_idx, test_sub_idx = next(
                inner_split.split(temp_df, temp_df["label"].values)
            )
        else:
            fallback_split = ShuffleSplit(
                n_splits=1, test_size=rel_test_ratio, random_state=seed
            )
            val_sub_idx, test_sub_idx = next(fallback_split.split(temp_df))
        val_df = temp_df.iloc[val_sub_idx].reset_index(drop=True)
        test_df = temp_df.iloc[test_sub_idx].reset_index(drop=True)

    # Strict zero-overlap verification
    train_ids = set(train_df["image_id"])
    val_ids = set(val_df["image_id"])
    test_ids = set(test_df["image_id"])
    assert train_ids.isdisjoint(val_ids), "Overlap detected between train and val splits."
    assert train_ids.isdisjoint(test_ids), "Overlap detected between train and test splits."
    assert val_ids.isdisjoint(test_ids), "Overlap detected between val and test splits."

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(output_dir / "train_split.csv", index=False)
        val_df.to_csv(output_dir / "val_split.csv", index=False)
        test_df.to_csv(output_dir / "test_split.csv", index=False)

    return train_df, val_df, test_df


def build_classification_transforms(
    input_size: Tuple[int, int] = INPUT_SIZE,
    is_train: bool = False,
) -> transforms.Compose:
    """
    Build PyTorch transforms.

    Validation and test transforms match `backend/app/services/image_service.py`
    (PIL BILINEAR resize to 300x300 + ToTensor + ImageNet normalization).
    """
    if not is_train:
        return transforms.Compose(
            [
                transforms.Resize(
                    input_size, interpolation=transforms.InterpolationMode.BILINEAR
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                size=input_size,
                scale=(0.88, 1.0),
                ratio=(0.95, 1.05),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(
                degrees=15, interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class RetinalClassificationDataset(Dataset):
    """PyTorch Dataset for 5-class Diabetic Retinopathy grading."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform or build_classification_transforms(is_train=False)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        with Image.open(row["image_path"]) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            tensor = self.transform(rgb)
        return tensor, int(row["label"])


def precache_split_images(
    df: pd.DataFrame,
    cache_dir: Path,
    size: Tuple[int, int] = INPUT_SIZE,
    max_workers: Optional[int] = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    Pre-resize a dataset split once to lossless PNGs in `cache_dir` so DataLoader
    with `num_workers=0` avoids repeatedly decoding multi-megapixel images each epoch.
    Each split uses its own isolated rows, preventing any cross-split leakage.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    work_df = df.reset_index(drop=True).copy()

    def _process(row_tuple: Tuple[int, str, str]) -> str:
        _idx, image_id, src_path = row_tuple
        safe_name = f"{Path(str(image_id)).stem}.png"
        dst_path = cache_dir / safe_name
        if not dst_path.is_file():
            with Image.open(src_path) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                resized = rgb.resize(size, Image.Resampling.BILINEAR)
                resized.save(dst_path, format="PNG")
        return str(dst_path)

    items = [
        (i, str(row["image_id"]), str(row["image_path"]))
        for i, row in work_df.iterrows()
    ]
    workers = max_workers or min(8, max(2, (os.cpu_count() or 4)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        iterator = pool.map(_process, items, chunksize=16)
        if show_progress and len(items) > 50:
            iterator = tqdm(iterator, total=len(items), desc=f"Pre-caching {cache_dir.name}")
        cached_paths = list(iterator)

    work_df["image_path"] = cached_paths
    return work_df
