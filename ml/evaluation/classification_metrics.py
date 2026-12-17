from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from ml.architectures.efficientnet import DR_CLASS_MAPPING
from ml.preprocessing.image_preprocessing import inspect_classification_dataset


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: List[int] = [0, 1, 2, 3, 4],
) -> Dict[str, Any]:
    """Compute DR grading metrics prioritizing Quadratic Weighted Kappa."""
    y_pred = np.argmax(y_prob, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    qwk = float(cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic"))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    roc_auc_ovr: Optional[float] = None
    try:
        present_classes = set(np.unique(y_true).tolist())
        if len(present_classes) == len(labels):
            roc_auc_ovr = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels)
            )
    except ValueError:
        roc_auc_ovr = None

    per_class = {}
    for idx, grade in enumerate(labels):
        per_class[str(grade)] = {
            "label": DR_CLASS_MAPPING.get(grade, f"Grade {grade}"),
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1_score": round(float(per_f1[idx]), 4),
            "support": int(support[idx]),
        }

    text_report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=[DR_CLASS_MAPPING[g] for g in labels],
        zero_division=0,
    )

    return {
        "quadratic_weighted_kappa": round(qwk, 4),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "roc_auc_ovr_macro": round(roc_auc_ovr, 4) if roc_auc_ovr is not None else None,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": text_report,
    }


@torch.no_grad()
def evaluate_model_on_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
    show_progress: bool = False,
    desc: str = "Evaluating",
) -> Tuple[Optional[float], Dict[str, Any], np.ndarray, np.ndarray]:
    """Run deterministic evaluation over a DataLoader and return (loss, metrics, y_true, y_prob)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    iterator = tqdm(loader, desc=desc, leave=False) if show_progress else loader
    for images, targets in iterator:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        if criterion is not None:
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * images.size(0)
        total_samples += images.size(0)

        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.detach().cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    avg_loss = (total_loss / max(1, total_samples)) if criterion is not None else None
    metrics = compute_classification_metrics(y_true, y_prob)
    return avg_loss, metrics, y_true, y_prob


def save_training_curves(history_df: pd.DataFrame, output_path: Path) -> None:
    if history_df.empty:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history_df["epoch"], history_df["train_acc"], label="Train Accuracy")
    axes[1].plot(history_df["epoch"], history_df["val_acc"], label="Val Accuracy")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(history_df["epoch"], history_df["val_qwk"], label="Val QWK", color="#0D9488")
    axes[2].set_title("Validation Quadratic Weighted Kappa")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("QWK")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix_plot(
    cm: List[List[int]],
    output_path: Path,
    title: str = "DR Severity Confusion Matrix",
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm, dtype=np.int64)
    labels = [f"G{i}\n{DR_CLASS_MAPPING[i]}" for i in range(5)]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(5))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_yticks(range(5))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Predicted Grade")
    ax.set_ylabel("True Grade")
    ax.set_title(title)

    thresh = arr.max() / 2.0 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "#0F172A",
                fontsize=9,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_per_class_metrics_plot(
    per_class: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grades = [str(i) for i in range(5)]
    precision = [per_class[g]["precision"] for g in grades]
    recall = [per_class[g]["recall"] for g in grades]
    f1 = [per_class[g]["f1_score"] for g in grades]

    x = np.arange(len(grades))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - width, precision, width, label="Precision", color="#0F2942")
    ax.bar(x, recall, width, label="Recall", color="#1D5B9B")
    ax.bar(x + width, f1, width, label="F1-Score", color="#0D9488")

    ax.set_xticks(x)
    ax.set_xticklabels([f"G{g}: {DR_CLASS_MAPPING[int(g)]}" for g in grades], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class DR Classification Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_sample_predictions_plot(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
    max_samples: int = 8,
) -> None:
    if df.empty or len(y_true) == 0:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = min(max_samples, len(df))
    cols = min(4, count)
    rows = int(np.ceil(count / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx in range(len(axes_flat)):
        ax = axes_flat[idx]
        if idx >= count:
            ax.axis("off")
            continue
        img_path = df.iloc[idx]["image_path"]
        with Image.open(img_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB").resize((300, 300))
            ax.imshow(rgb)
        true_g = int(y_true[idx])
        pred_g = int(np.argmax(y_prob[idx]))
        conf = float(y_prob[idx, pred_g]) * 100.0
        color = "#15803D" if true_g == pred_g else "#B91C1C"
        ax.set_title(
            f"True: G{true_g} | Pred: G{pred_g} ({conf:.1f}%)",
            color=color,
            fontsize=9.5,
        )
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def inspect_idrid_disease_grading(
    idrid_root: Path,
) -> Tuple[bool, Optional[pd.DataFrame], Dict[str, Any]]:
    """
    Verify whether uploaded IDRiD directory contains image-level Disease Grading labels
    compatible with the 5-grade APTOS DR scale (0..4).
    """
    if not idrid_root.exists():
        return False, None, {"status": "missing_directory", "path": str(idrid_root)}

    csv_candidates = list(idrid_root.rglob("*.csv"))
    grading_csvs = [
        p
        for p in csv_candidates
        if any(tok in p.name.lower() for tok in ("grad", "label", "groundtruth", "b."))
    ]

    for csv_path in grading_csvs or csv_candidates:
        try:
            df_probe = pd.read_csv(csv_path, nrows=5)
            cols = [str(c).strip() for c in df_probe.columns]
            has_id = any(c in cols for c in ("Image name", "id_code", "image", "image_id"))
            has_grade = any(
                c in cols for c in ("Retinopathy grade", "diagnosis", "grade", "level")
            )
            if not (has_id and has_grade):
                continue

            # Search nearby/subdirectories for matching images
            img_dirs = [
                d
                for d in [csv_path.parent, *idrid_root.rglob("*")]
                if d.is_dir()
                and any(
                    f.suffix.lower() in (".jpg", ".jpeg", ".png")
                    for f in d.iterdir()
                    if f.is_file()
                )
            ]
            for img_dir in img_dirs:
                clean_df, report = inspect_classification_dataset(
                    csv_path=csv_path,
                    image_dir=img_dir,
                    check_duplicates=False,
                )
                if len(clean_df) > 0:
                    return True, clean_df, {"status": "compatible", **report}
        except Exception:
            continue

    return (
        False,
        None,
        {
            "status": "incompatible_or_unavailable",
            "reason": (
                "No CSV with compatible image-level DR grading labels (0-4) and matching "
                "fundus images was found in the IDRiD directory."
            ),
            "csv_files_found": [str(p) for p in csv_candidates],
        },
    )
