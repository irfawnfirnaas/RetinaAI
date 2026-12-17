"""
Loss functions tailored for sparse, imbalanced, multi-label retinal lesion segmentation.

IDRiD lesion foreground pixels represent <1% of the image (Microaneurysms ~0.11%),
so combining capped positive-weighted BCEWithLogitsLoss with batch-level Multi-Label
Soft Dice Loss (plus optional Tversky loss for small-lesion recall) prevents
background pixels from dominating optimization.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from ml.architectures.unet import LESION_CLASS_CHANNELS


def compute_lesion_pos_weights(
    train_df: pd.DataFrame,
    num_classes: int = 4,
    min_weight: float = 1.0,
    max_weight: float = 25.0,
    sample_size: Optional[int] = None,
) -> torch.Tensor:
    """
    Estimate capped `pos_weight = neg_pixels / pos_pixels` per lesion channel strictly
    from the training dataframe (`cached_mask_path` or raw mask paths).
    """
    work_df = train_df if sample_size is None else train_df.head(sample_size)
    pos_counts = np.zeros(num_classes, dtype=np.float64)
    total_pixels = 0.0

    for _, row in work_df.iterrows():
        cached_mask = str(row.get("cached_mask_path", "") or "").strip()
        if cached_mask and Path(cached_mask).is_file():
            with np.load(cached_mask) as npz:
                arr = npz["masks"].astype(np.uint8)
            h, w = arr.shape[-2], arr.shape[-1]
            total_pixels += float(h * w)
            for idx in range(num_classes):
                pos_counts[idx] += float((arr[idx] > 0).sum())
        else:
            w_img = int(row.get("width", 512))
            h_img = int(row.get("height", 512))
            total_pixels += float(max(1, w_img * h_img))
            for idx, cls_name in enumerate(LESION_CLASS_CHANNELS[:num_classes]):
                mp = str(row.get(f"{cls_name}_path", "") or "").strip()
                if mp:
                    try:
                        with Image.open(mp) as m_img:
                            m_arr = np.asarray(m_img)
                            pos_counts[idx] += float((m_arr > 0).sum())
                    except OSError:
                        pass

    if total_pixels <= 0.0:
        return torch.ones(num_classes, dtype=torch.float32)

    weights = []
    for idx in range(num_classes):
        pos = max(pos_counts[idx], 1.0)
        neg = max(total_pixels - pos, 1.0)
        raw_ratio = np.sqrt(neg / pos)  # Sqrt-damped positive weight avoids gradient explosion
        weights.append(float(np.clip(raw_ratio, min_weight, max_weight)))
    return torch.tensor(weights, dtype=torch.float32)


class BatchMultiLabelSoftDiceLoss(nn.Module):
    """
    Batch-level per-channel Soft Dice loss over 4 independent sigmoid channels.
    Aggregating TP/FP/FN across (B, H, W) per channel handles sparse classes like
    Soft Exudates (which may be all-zero in individual images) without unstable division.
    """

    def __init__(
        self,
        smooth: float = 1.0,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.smooth = smooth
        self.register_buffer("class_weights", class_weights if class_weights is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (0, 2, 3)  # batch, height, width -> keep C channels separate
        intersection = torch.sum(probs * targets, dim=dims)
        cardinality = torch.sum(probs + targets, dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss_per_channel = 1.0 - dice_score

        if self.class_weights is not None:
            w = self.class_weights.to(logits.device)
            w = w / w.mean()
            return (dice_loss_per_channel * w).mean()
        return dice_loss_per_channel.mean()


class MultiLabelTverskyLoss(nn.Module):
    """
    Optional Tversky loss (beta > alpha penalizes False Negatives more strongly),
    useful for recall of tiny Microaneurysms.
    """

    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (0, 2, 3)
        tp = torch.sum(probs * targets, dim=dims)
        fp = torch.sum(probs * (1.0 - targets), dim=dims)
        fn = torch.sum((1.0 - probs) * targets, dim=dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return (1.0 - tversky).mean()


class CombinedBCEDiceLoss(nn.Module):
    """Weighted sum of multi-label BCEWithLogitsLoss and BatchMultiLabelSoftDiceLoss."""

    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        use_tversky: bool = False,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)
        self.region_loss: nn.Module = (
            MultiLabelTverskyLoss(alpha=0.3, beta=0.7)
            if use_tversky
            else BatchMultiLabelSoftDiceLoss()
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pw = self.pos_weight.to(logits.device).view(1, -1, 1, 1) if self.pos_weight is not None else None
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
        region = self.region_loss(logits, targets)
        return self.bce_weight * bce + self.dice_weight * region
