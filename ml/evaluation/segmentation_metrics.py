"""
Per-lesion segmentation evaluation metrics (Dice, IoU, Precision, Recall)
and qualitative overlay visualization utilities.

Background pixels are excluded from Dice/IoU/Precision/Recall so extreme
background dominance (>98% of pixels) never inflates reported lesion scores.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn

from ml.architectures.unet import (
    LESION_CLASS_CHANNELS,
    LESION_DISPLAY_NAMES,
    LESION_RGBA_COLORS,
)


def compute_segmentation_metrics_from_counts(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    eps: float = 1e-7,
) -> Dict[str, Any]:
    """
    Compute per-lesion Dice, IoU, Precision, Recall from accumulated TP/FP/FN counts.
    """
    per_class: Dict[str, Dict[str, Any]] = {}
    dice_vals: List[float] = []
    iou_vals: List[float] = []
    prec_vals: List[float] = []
    rec_vals: List[float] = []

    for idx, cls_name in enumerate(LESION_CLASS_CHANNELS):
        c_tp = float(tp[idx])
        c_fp = float(fp[idx])
        c_fn = float(fn[idx])

        if c_tp == 0.0 and c_fp == 0.0 and c_fn == 0.0:
            dice = 1.0
            iou = 1.0
            precision = 1.0
            recall = 1.0
        else:
            dice = (2.0 * c_tp) / max(2.0 * c_tp + c_fp + c_fn, eps)
            iou = c_tp / max(c_tp + c_fp + c_fn, eps)
            precision = c_tp / max(c_tp + c_fp, eps)
            recall = c_tp / max(c_tp + c_fn, eps)

        per_class[cls_name] = {
            "display_name": LESION_DISPLAY_NAMES[cls_name],
            "dice": round(float(dice), 4),
            "iou": round(float(iou), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "tp_pixels": int(c_tp),
            "fp_pixels": int(c_fp),
            "fn_pixels": int(c_fn),
            "gt_positive_pixels": int(c_tp + c_fn),
            "pred_positive_pixels": int(c_tp + c_fp),
        }
        dice_vals.append(float(dice))
        iou_vals.append(float(iou))
        prec_vals.append(float(precision))
        rec_vals.append(float(recall))

    return {
        "mean_dice": round(float(np.mean(dice_vals)), 4),
        "mean_iou": round(float(np.mean(iou_vals)), 4),
        "mean_precision": round(float(np.mean(prec_vals)), 4),
        "mean_recall": round(float(np.mean(rec_vals)), 4),
        "per_class": per_class,
    }


@torch.no_grad()
def evaluate_segmentation_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
    threshold: float = 0.5,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """
    Evaluate model on a validation or held-out test DataLoader and return
    (avg_loss, metrics_dict). Accumulates pixel counts across the full split.
    """
    model.eval()
    num_classes = len(LESION_CLASS_CHANNELS)
    tp = np.zeros(num_classes, dtype=np.float64)
    fp = np.zeros(num_classes, dtype=np.float64)
    fn = np.zeros(num_classes, dtype=np.float64)

    total_loss = 0.0
    total_samples = 0

    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(imgs)
        if criterion is not None:
            loss = criterion(logits, masks)
            total_loss += float(loss.item()) * imgs.size(0)

        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).to(dtype=torch.bool)
        truth = (masks > 0.5).to(dtype=torch.bool)

        tp += torch.sum(preds & truth, dim=(0, 2, 3)).detach().cpu().numpy()
        fp += torch.sum(preds & ~truth, dim=(0, 2, 3)).detach().cpu().numpy()
        fn += torch.sum(~preds & truth, dim=(0, 2, 3)).detach().cpu().numpy()
        total_samples += imgs.size(0)

    avg_loss = (total_loss / max(1, total_samples)) if criterion is not None else None
    metrics = compute_segmentation_metrics_from_counts(tp, fp, fn)
    metrics["threshold"] = threshold
    metrics["num_samples"] = int(total_samples)
    return avg_loss, metrics


def build_lesion_overlay_rgb(
    base_rgb: np.ndarray,
    mask_chw: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """
    Composite binary 4-channel masks (4, H, W) onto an RGB uint8 fundus image
    using consistent RetinaAI legend colors:
      - microaneurysms: Red
      - hemorrhages: Orange
      - hard_exudates: Yellow
      - soft_exudates: Cyan
    Preserves the underlying fundus image everywhere outside lesion pixels.
    """
    out = base_rgb.astype(np.float32).copy()
    for idx, cls_name in enumerate(LESION_CLASS_CHANNELS):
        positive = mask_chw[idx] > 0.5
        if not np.any(positive):
            continue
        r, g, b, _ = LESION_RGBA_COLORS[cls_name]
        color_vec = np.array([r, g, b], dtype=np.float32)
        out[positive] = (1.0 - alpha) * out[positive] + alpha * color_vec
    return np.clip(out, 0, 255).astype(np.uint8)


def render_rgba_lesion_layers(
    binary_masks: Dict[str, np.ndarray],
) -> Tuple[Dict[str, Image.Image], Image.Image]:
    """
    Build transparent RGBA mask PNG layers per lesion plus `combined_overlay` RGBA image.
    Matches `backend/app/services/visualization_service.py::save_lesion_overlays`.
    """
    layers: Dict[str, Image.Image] = {}
    combined: Optional[Image.Image] = None

    for cls_name in LESION_CLASS_CHANNELS:
        mask = binary_masks[cls_name]
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[mask > 0] = LESION_RGBA_COLORS[cls_name]
        layer_img = Image.fromarray(rgba, mode="RGBA")
        layers[cls_name] = layer_img
        combined = layer_img.copy() if combined is None else Image.alpha_composite(combined, layer_img)

    if combined is None:
        raise ValueError("binary_masks cannot be empty.")
    return layers, combined


def save_segmentation_training_curves(
    history_df: pd.DataFrame,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title("U-Net Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Combined BCE + Dice Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history_df["epoch"], history_df["val_mean_dice"], label="Val Mean Dice", color="#0EA5E9", marker="o", markersize=3)
    axes[1].plot(history_df["epoch"], history_df["val_mean_iou"], label="Val Mean IoU", color="#10B981", marker="s", markersize=3)
    axes[1].set_title("Validation Mean Dice & IoU")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_lesion_metrics_bar_chart(
    per_class_metrics: Dict[str, Dict[str, Any]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = [per_class_metrics[c]["display_name"] for c in LESION_CLASS_CHANNELS]
    dice = [per_class_metrics[c]["dice"] for c in LESION_CLASS_CHANNELS]
    iou = [per_class_metrics[c]["iou"] for c in LESION_CLASS_CHANNELS]
    prec = [per_class_metrics[c]["precision"] for c in LESION_CLASS_CHANNELS]
    rec = [per_class_metrics[c]["recall"] for c in LESION_CLASS_CHANNELS]

    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 1.5 * w, dice, w, label="Dice", color="#2563EB")
    ax.bar(x - 0.5 * w, iou, w, label="IoU", color="#06B6D4")
    ax.bar(x + 0.5 * w, prec, w, label="Precision", color="#10B981")
    ax.bar(x + 1.5 * w, rec, w, label="Recall", color="#F59E0B")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-Lesion Segmentation Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_qualitative_segmentation_grid(
    samples: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """
    Save 4-column comparison grid for selected images:
      Col 1: Original Fundus Image
      Col 2: Ground Truth Lesion Masks (colored on dark canvas)
      Col 3: Predicted Lesion Masks (colored on dark canvas)
      Col 4: Combined Predicted Overlay on Original Image
    Each item in `samples` is `(image_id, orig_rgb_uint8, gt_mask_chw, pred_mask_chw)`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 4, figsize=(16, 4.0 * n))
    if n == 1:
        axes = axes[None, :]

    col_titles = [
        "Original Fundus",
        "Ground Truth Masks",
        "Predicted Masks",
        "Combined Overlay",
    ]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=11, fontweight="bold")

    for row_idx, (img_id, orig_rgb, gt_chw, pred_chw) in enumerate(samples):
        dark_canvas = np.zeros_like(orig_rgb, dtype=np.uint8)
        gt_vis = build_lesion_overlay_rgb(dark_canvas, gt_chw, alpha=1.0)
        pred_vis = build_lesion_overlay_rgb(dark_canvas, pred_chw, alpha=1.0)
        overlay_vis = build_lesion_overlay_rgb(orig_rgb, pred_chw, alpha=0.60)

        axes[row_idx, 0].imshow(orig_rgb)
        axes[row_idx, 0].set_ylabel(img_id, fontsize=10, fontweight="bold")
        axes[row_idx, 1].imshow(gt_vis)
        axes[row_idx, 2].imshow(pred_vis)
        axes[row_idx, 3].imshow(overlay_vis)

        for c in range(4):
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
