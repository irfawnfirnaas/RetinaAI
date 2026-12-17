from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ml.architectures.efficientnet import (
    DR_CLASS_MAPPING,
    GRADCAM_TARGET_LAYER,
    build_efficientnet_b3,
    freeze_backbone,
    get_parameter_groups,
    load_strict_state_dict,
    unfreeze_partial_backbone,
    verify_efficientnet_architecture,
    verify_frozen_backbone,
)
from ml.evaluation.classification_metrics import evaluate_model_on_loader
from ml.preprocessing.preprocessing import get_preprocessing_config


@dataclass
class ClassificationTrainConfig:
    stage1_epochs: int = 6
    stage2_epochs: int = 4
    stage2_unfreeze_blocks: int = 2
    target_stage1_qwk: float = 0.80
    force_stage2: bool = False
    batch_size: int = 16
    stage1_lr: float = 1e-3
    stage2_backbone_lr: float = 5e-5
    stage2_head_lr: float = 3e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 3
    use_focal_loss: bool = False
    focal_gamma: float = 2.0
    seed: int = 42
    num_workers: int = 0
    persistent_workers: bool = False
    use_amp: bool = True
    show_progress: bool = True
    device: str = "auto"
    model_version: str = "efficientnet-b3-v1.0.0"
    checkpoints_dir: str = "./checkpoints/efficientnet_b3"
    final_models_dir: str = "./final_models"
    evaluation_dir: str = "./evaluation/classification"
    logs_dir: str = "./logs"


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(configured: str) -> torch.device:
    if configured == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if configured == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(configured)


def compute_class_weights(train_df: pd.DataFrame, num_classes: int = 5) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights strictly from the training split."""
    counts = train_df["label"].value_counts().to_dict()
    total = float(len(train_df))
    weights = []
    for cls_idx in range(num_classes):
        cls_count = float(counts.get(cls_idx, 0))
        weights.append(total / (num_classes * max(cls_count, 1.0)))
    tensor = torch.tensor(weights, dtype=torch.float32)
    return tensor / tensor.mean()


class FocalLoss(nn.Module):
    """Optional multi-class Focal Loss for class-imbalance ablation experiments."""

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal = ((1.0 - pt) ** self.gamma) * ce_loss
        if self.weight is not None:
            alpha_t = self.weight.to(logits.device)[targets]
            focal = alpha_t * focal
        return focal.mean()


def build_criterion(
    train_df: pd.DataFrame,
    config: ClassificationTrainConfig,
    device: torch.device,
) -> nn.Module:
    class_weights = compute_class_weights(train_df, num_classes=5).to(device)
    if config.use_focal_loss:
        return FocalLoss(weight=class_weights, gamma=config.focal_gamma)
    return nn.CrossEntropyLoss(weight=class_weights)


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler],
    amp_enabled: bool,
    *,
    show_progress: bool = True,
    desc: str = "Training",
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    iterator = tqdm(loader, desc=desc, leave=False) if show_progress else loader
    for images, targets in iterator:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += float(loss.item()) * images.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == targets).sum().item())
        total += images.size(0)

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix(
                loss=f"{running_loss / max(1, total):.4f}",
                acc=f"{correct / max(1, total):.3f}",
            )

    return running_loss / max(1, total), correct / max(1, total)


def save_training_checkpoint(
    path: Path,
    *,
    stage: int,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    scaler: Optional[torch.amp.GradScaler],
    best_qwk: float,
    history: List[Dict[str, Any]],
    config: ClassificationTrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "best_qwk": best_qwk,
        "history": history,
        "config": asdict(config),
    }
    torch.save(payload, path)


def run_two_stage_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_df: pd.DataFrame,
    config: ClassificationTrainConfig,
    resume_from: Optional[Path] = None,
) -> Tuple[nn.Module, pd.DataFrame, Path]:
    """
    Execute transfer learning:
      Stage 1: Frozen pretrained backbone, train 5-class classifier head with early stopping on QWK.
      Stage 2 (optional): If validation QWK < config.target_stage1_qwk (or force_stage2=True),
        unfreeze only the final `stage2_unfreeze_blocks` feature blocks + classifier and fine-tune
        with differential LRs and cosine annealing.
    """
    set_reproducible_seed(config.seed)
    device = resolve_device(config.device)
    model.to(device)
    verify_efficientnet_architecture(model)

    amp_enabled = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler(device="cuda", enabled=amp_enabled) if amp_enabled else None
    criterion = build_criterion(train_df, config, device)

    ckpt_dir = Path(config.checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "best_checkpoint.pth"
    latest_ckpt_path = ckpt_dir / "latest_checkpoint.pth"

    history: List[Dict[str, Any]] = []
    best_qwk = -1.0
    start_stage = 1
    start_epoch = 0

    resume_state = None
    if resume_from and resume_from.is_file():
        resume_state = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(resume_state["model_state_dict"])
        best_qwk = float(resume_state.get("best_qwk", -1.0))
        history = list(resume_state.get("history", []))
        start_stage = int(resume_state.get("stage", 1))
        start_epoch = int(resume_state.get("epoch", 0))
        if scaler is not None and resume_state.get("scaler_state_dict"):
            scaler.load_state_dict(resume_state["scaler_state_dict"])

    global_epoch = len(history)

    # ---------------- STAGE 1: Frozen Backbone (Head Only) ----------------
    if start_stage == 1 and config.stage1_epochs > 0:
        freeze_backbone(model)
        trainable_s1, total_s1 = verify_frozen_backbone(model)
        print(
            f"[Stage 1] Frozen backbone: training {trainable_s1:,} / {total_s1:,} parameters "
            f"(max {config.stage1_epochs} epochs)."
        )

        opt_s1 = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.stage1_lr,
            weight_decay=config.weight_decay,
        )
        if resume_state and resume_state.get("stage") == 1:
            opt_s1.load_state_dict(resume_state["optimizer_state_dict"])

        s1_no_improve = 0
        for epoch_idx in range(start_epoch, config.stage1_epochs):
            global_epoch += 1
            t0 = time.perf_counter()
            tr_loss, tr_acc = _train_one_epoch(
                model,
                train_loader,
                opt_s1,
                criterion,
                device,
                scaler,
                amp_enabled,
                show_progress=config.show_progress,
                desc=f"Stage 1 Epoch {epoch_idx + 1}/{config.stage1_epochs}",
            )
            val_loss, val_metrics, _, _ = evaluate_model_on_loader(
                model,
                val_loader,
                device,
                criterion,
                show_progress=config.show_progress,
                desc="Stage 1 Val",
            )
            elapsed = time.perf_counter() - t0
            val_qwk = float(val_metrics["quadratic_weighted_kappa"])
            val_acc = float(val_metrics["accuracy"])

            history.append(
                {
                    "epoch": global_epoch,
                    "stage": 1,
                    "train_loss": round(tr_loss, 5),
                    "train_acc": round(tr_acc, 4),
                    "val_loss": round(float(val_loss or 0.0), 5),
                    "val_acc": round(val_acc, 4),
                    "val_qwk": round(val_qwk, 4),
                    "val_macro_f1": float(val_metrics["macro_f1"]),
                    "epoch_seconds": round(elapsed, 2),
                }
            )
            print(
                f"Stage 1 Epoch {epoch_idx + 1}/{config.stage1_epochs} | "
                f"train_loss={tr_loss:.4f} val_loss={float(val_loss or 0.0):.4f} "
                f"val_acc={val_acc:.4f} val_qwk={val_qwk:.4f} ({elapsed:.1f}s)"
            )

            if val_qwk > best_qwk:
                best_qwk = val_qwk
                s1_no_improve = 0
                save_training_checkpoint(
                    best_ckpt_path,
                    stage=1,
                    epoch=epoch_idx + 1,
                    model=model,
                    optimizer=opt_s1,
                    scheduler=None,
                    scaler=scaler,
                    best_qwk=best_qwk,
                    history=history,
                    config=config,
                )
            else:
                s1_no_improve += 1

            save_training_checkpoint(
                latest_ckpt_path,
                stage=1,
                epoch=epoch_idx + 1,
                model=model,
                optimizer=opt_s1,
                scheduler=None,
                scaler=scaler,
                best_qwk=best_qwk,
                history=history,
                config=config,
            )

            if s1_no_improve >= config.early_stopping_patience:
                print(
                    f"[Stage 1] Early stopping triggered after {epoch_idx + 1} epochs "
                    f"(best val_qwk={best_qwk:.4f})."
                )
                break

        start_epoch = 0
        resume_state = None

    # ---------------- STAGE 2: Optional Partial Fine-Tuning ----------------
    need_stage2 = config.force_stage2 or (best_qwk < config.target_stage1_qwk)
    if config.stage2_epochs > 0 and (start_stage == 2 or need_stage2):
        # Load best Stage 1 weights before partial fine-tuning when transitioning from Stage 1
        if start_stage == 1 and best_ckpt_path.is_file():
            best_s1 = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(best_s1["model_state_dict"])

        trainable_s2, total_s2 = unfreeze_partial_backbone(
            model, num_final_blocks=config.stage2_unfreeze_blocks
        )
        print(
            f"[Stage 2] Partial fine-tuning (final {config.stage2_unfreeze_blocks} blocks + head): "
            f"{trainable_s2:,} / {total_s2:,} trainable params (best Stage 1 QWK={best_qwk:.4f} "
            f"< target {config.target_stage1_qwk:.4f})."
        )

        param_groups = get_parameter_groups(
            model,
            backbone_lr=config.stage2_backbone_lr,
            head_lr=config.stage2_head_lr,
            weight_decay=config.weight_decay,
        )
        opt_s2 = torch.optim.AdamW(param_groups)
        sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s2, T_max=max(1, config.stage2_epochs), eta_min=1e-6
        )

        if resume_state and resume_state.get("stage") == 2:
            opt_s2.load_state_dict(resume_state["optimizer_state_dict"])
            if resume_state.get("scheduler_state_dict"):
                sched_s2.load_state_dict(resume_state["scheduler_state_dict"])

        epochs_no_improve = 0
        s2_start = start_epoch if start_stage == 2 else 0

        for epoch_idx in range(s2_start, config.stage2_epochs):
            global_epoch += 1
            t0 = time.perf_counter()
            tr_loss, tr_acc = _train_one_epoch(
                model,
                train_loader,
                opt_s2,
                criterion,
                device,
                scaler,
                amp_enabled,
                show_progress=config.show_progress,
                desc=f"Stage 2 Epoch {epoch_idx + 1}/{config.stage2_epochs}",
            )
            sched_s2.step()

            val_loss, val_metrics, _, _ = evaluate_model_on_loader(
                model,
                val_loader,
                device,
                criterion,
                show_progress=config.show_progress,
                desc="Stage 2 Val",
            )
            elapsed = time.perf_counter() - t0
            val_qwk = float(val_metrics["quadratic_weighted_kappa"])
            val_acc = float(val_metrics["accuracy"])

            history.append(
                {
                    "epoch": global_epoch,
                    "stage": 2,
                    "train_loss": round(tr_loss, 5),
                    "train_acc": round(tr_acc, 4),
                    "val_loss": round(float(val_loss or 0.0), 5),
                    "val_acc": round(val_acc, 4),
                    "val_qwk": round(val_qwk, 4),
                    "val_macro_f1": float(val_metrics["macro_f1"]),
                    "epoch_seconds": round(elapsed, 2),
                }
            )
            print(
                f"Stage 2 Epoch {epoch_idx + 1}/{config.stage2_epochs} | "
                f"train_loss={tr_loss:.4f} val_loss={float(val_loss or 0.0):.4f} "
                f"val_acc={val_acc:.4f} val_qwk={val_qwk:.4f} ({elapsed:.1f}s)"
            )

            if val_qwk > best_qwk:
                best_qwk = val_qwk
                epochs_no_improve = 0
                save_training_checkpoint(
                    best_ckpt_path,
                    stage=2,
                    epoch=epoch_idx + 1,
                    model=model,
                    optimizer=opt_s2,
                    scheduler=sched_s2,
                    scaler=scaler,
                    best_qwk=best_qwk,
                    history=history,
                    config=config,
                )
            else:
                epochs_no_improve += 1

            save_training_checkpoint(
                latest_ckpt_path,
                stage=2,
                epoch=epoch_idx + 1,
                model=model,
                optimizer=opt_s2,
                scheduler=sched_s2,
                scaler=scaler,
                best_qwk=best_qwk,
                history=history,
                config=config,
            )

            if epochs_no_improve >= config.early_stopping_patience:
                print(
                    f"[Stage 2] Early stopping triggered after {epoch_idx + 1} epochs "
                    f"(best val_qwk={best_qwk:.4f})."
                )
                break
    elif config.stage2_epochs > 0 and not need_stage2:
        print(
            f"[Stage 2] Skipped automatically: Stage 1 val_qwk={best_qwk:.4f} "
            f"already meets target_stage1_qwk={config.target_stage1_qwk:.4f}."
        )

    if best_ckpt_path.is_file():
        best_state = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state_dict"])

    history_df = pd.DataFrame(history)
    eval_dir = Path(config.evaluation_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    history_df.to_csv(eval_dir / "training_history.csv", index=False)

    return model, history_df, best_ckpt_path


def export_classification_artifacts(
    model: nn.Module,
    config: ClassificationTrainConfig,
    evaluation_report: Dict[str, Any],
    history_df: Optional[pd.DataFrame] = None,
) -> Dict[str, str]:
    """
    Export clean state_dict (`efficientnet_b3_best.pth`), config JSONs, standalone
    preprocessing/inference files, history CSV, and evaluation JSON, then verify
    strict loading with `timm.create_model("efficientnet_b3", pretrained=False, num_classes=5)`.
    """
    final_dir = Path(config.final_models_dir)
    eval_dir = Path(config.evaluation_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    weights_path = final_dir / "efficientnet_b3_best.pth"
    clean_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(clean_state, weights_path)

    verified_model = load_strict_state_dict(weights_path, num_classes=5, device="cpu")
    verify_efficientnet_architecture(verified_model)

    config_payload = {
        "architecture": "efficientnet_b3",
        "library": "timm",
        "pretrained_backend_init": 'timm.create_model("efficientnet_b3", pretrained=False, num_classes=5)',
        "num_classes": 5,
        "gradcam_target_layer": GRADCAM_TARGET_LAYER,
        "model_version": config.model_version,
        "preprocessing": get_preprocessing_config(),
        "training_config": asdict(config),
    }
    config_path = final_dir / "efficientnet_config.json"
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    class_map_path = final_dir / "class_mapping.json"
    class_map_path.write_text(
        json.dumps({str(k): v for k, v in DR_CLASS_MAPPING.items()}, indent=2),
        encoding="utf-8",
    )

    ml_root = Path(__file__).resolve().parent.parent
    src_preproc = ml_root / "preprocessing" / "preprocessing.py"
    src_infer = ml_root / "inference" / "classification_inference.py"
    if src_preproc.is_file():
        shutil.copy2(src_preproc, final_dir / "preprocessing.py")
    if src_infer.is_file():
        shutil.copy2(src_infer, final_dir / "classification_inference.py")

    if history_df is not None and not history_df.empty:
        history_df.to_csv(eval_dir / "training_history.csv", index=False)

    report_path = eval_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")

    return {
        "weights_path": str(weights_path),
        "config_path": str(config_path),
        "class_mapping_path": str(class_map_path),
        "evaluation_report_path": str(report_path),
    }
