"""
Pretrained-encoder U-Net training loop, checkpoint resume, and artifact export.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ml.architectures.unet import (
    LESION_CLASS_CHANNELS,
    LESION_DISPLAY_NAMES,
    LESION_RGBA_COLORS,
    PretrainedEncoderUNet,
    freeze_encoder,
    get_unet_parameter_groups,
    unfreeze_all_unet,
    verify_frozen_encoder,
    verify_unet_architecture,
)
from ml.evaluation.segmentation_metrics import evaluate_segmentation_loader
from ml.preprocessing.segmentation_preprocessing import (
    SEGMENTATION_INPUT_SIZE,
    get_segmentation_preprocessing_config,
)
from ml.training.segmentation_losses import (
    CombinedBCEDiceLoss,
    compute_lesion_pos_weights,
)
from ml.training.train_classification import resolve_device, set_reproducible_seed


@dataclass
class SegmentationTrainConfig:
    encoder_name: str = "resnet34"
    input_size: Tuple[int, int] = SEGMENTATION_INPUT_SIZE
    num_classes: int = 4
    stage1_freeze_epochs: int = 5
    stage2_epochs: int = 35
    batch_size: int = 4
    stage1_lr: float = 1e-3
    encoder_lr: float = 1e-4
    decoder_lr: float = 5e-4
    weight_decay: float = 1e-4
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    use_tversky: bool = False
    max_pos_weight: float = 20.0
    threshold: float = 0.5
    early_stopping_patience: int = 10
    seed: int = 42
    num_workers: int = 0
    persistent_workers: bool = False
    use_amp: bool = True
    show_progress: bool = True
    device: str = "auto"
    model_version: str = "unet-resnet34-v1.0.0"
    checkpoints_dir: str = "./checkpoints/unet"
    final_models_dir: str = "./final_models"
    evaluation_dir: str = "./evaluation/segmentation"
    logs_dir: str = "./logs"


def build_segmentation_criterion(
    train_df: pd.DataFrame,
    config: SegmentationTrainConfig,
    device: torch.device,
) -> CombinedBCEDiceLoss:
    pos_w = compute_lesion_pos_weights(
        train_df,
        num_classes=config.num_classes,
        min_weight=1.0,
        max_weight=config.max_pos_weight,
    ).to(device)
    return CombinedBCEDiceLoss(
        pos_weight=pos_w,
        bce_weight=config.bce_weight,
        dice_weight=config.dice_weight,
        use_tversky=config.use_tversky,
    ).to(device)


def save_segmentation_checkpoint(
    path: Path,
    *,
    stage: int,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    scaler: Optional[torch.amp.GradScaler],
    best_dice: float,
    history: List[Dict[str, Any]],
    config: SegmentationTrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_dice": best_dice,
        "history": history,
        "config": asdict(config),
    }
    torch.save(payload, path)


def _train_segmentation_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler],
    amp_enabled: bool,
    desc: str,
    show_progress: bool = True,
) -> float:
    model.train()
    running_loss = 0.0
    total_samples = 0

    iterator = tqdm(loader, desc=desc, leave=False) if show_progress else loader
    for imgs, masks in iterator:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(imgs)
            loss = criterion(logits, masks)

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += float(loss.item()) * imgs.size(0)
        total_samples += imgs.size(0)
        if show_progress and isinstance(iterator, tqdm):
            iterator.set_postfix(loss=f"{running_loss / max(1, total_samples):.4f}")

    return running_loss / max(1, total_samples)


def run_segmentation_training(
    model: PretrainedEncoderUNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_df: pd.DataFrame,
    config: SegmentationTrainConfig,
    resume_from: Optional[Path] = None,
) -> Tuple[PretrainedEncoderUNet, pd.DataFrame, Path]:
    """
    Two-stage U-Net training:
      - Stage 1 (warmup): Freeze pretrained encoder, train U-Net decoder + head.
      - Stage 2 (joint fine-tuning): Unfreeze encoder & decoder with differential LRs,
        CosineAnnealingLR, and early stopping monitored on validation mean Dice.
    """
    set_reproducible_seed(config.seed)
    device = resolve_device(config.device)
    model.to(device)
    verify_unet_architecture(model, num_classes=config.num_classes)

    amp_enabled = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler(device="cuda", enabled=amp_enabled) if amp_enabled else None
    criterion = build_segmentation_criterion(train_df, config, device)

    ckpt_dir = Path(config.checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "best_checkpoint.pth"
    latest_ckpt_path = ckpt_dir / "latest_checkpoint.pth"

    history: List[Dict[str, Any]] = []
    best_dice = -1.0
    start_stage = 1
    start_epoch = 0
    resume_state: Optional[Dict[str, Any]] = None

    if resume_from is not None and resume_from.is_file():
        resume_state = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(resume_state["model_state_dict"])
        best_dice = float(resume_state.get("best_dice", -1.0))
        history = list(resume_state.get("history", []))
        start_stage = int(resume_state.get("stage", 1))
        start_epoch = int(resume_state.get("epoch", 0))
        if scaler is not None and resume_state.get("scaler_state_dict"):
            scaler.load_state_dict(resume_state["scaler_state_dict"])

    global_epoch = len(history)

    # Stage 1: Frozen-encoder decoder warmup
    if start_stage == 1 and config.stage1_freeze_epochs > 0:
        freeze_encoder(model)
        tr_p, tot_p = verify_frozen_encoder(model)
        print(
            f"[Stage 1] Frozen encoder warmup: training {tr_p:,} / {tot_p:,} decoder params "
            f"({config.stage1_freeze_epochs} epochs)."
        )
        opt_s1 = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.stage1_lr,
            weight_decay=config.weight_decay,
        )
        if resume_state and resume_state.get("stage") == 1:
            opt_s1.load_state_dict(resume_state["optimizer_state_dict"])

        for ep in range(start_epoch, config.stage1_freeze_epochs):
            global_epoch += 1
            t0 = time.perf_counter()
            tr_loss = _train_segmentation_epoch(
                model,
                train_loader,
                opt_s1,
                criterion,
                device,
                scaler,
                amp_enabled,
                desc=f"Stage 1 {ep + 1}/{config.stage1_freeze_epochs}",
                show_progress=config.show_progress,
            )
            val_loss, val_m = evaluate_segmentation_loader(
                model, val_loader, device, criterion, threshold=config.threshold
            )
            elapsed = time.perf_counter() - t0
            v_dice = float(val_m["mean_dice"])
            v_iou = float(val_m["mean_iou"])
            record = {
                "epoch": global_epoch,
                "stage": 1,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(float(val_loss or 0.0), 5),
                "val_mean_dice": round(v_dice, 4),
                "val_mean_iou": round(v_iou, 4),
                "ma_dice": val_m["per_class"]["microaneurysms"]["dice"],
                "he_dice": val_m["per_class"]["hemorrhages"]["dice"],
                "ex_dice": val_m["per_class"]["hard_exudates"]["dice"],
                "se_dice": val_m["per_class"]["soft_exudates"]["dice"],
                "epoch_seconds": round(elapsed, 2),
            }
            history.append(record)
            print(
                f"Stage 1 Ep {ep + 1}/{config.stage1_freeze_epochs} | "
                f"train_loss={tr_loss:.4f} val_loss={float(val_loss or 0.0):.4f} "
                f"mean_dice={v_dice:.4f} (MA={record['ma_dice']:.3f} HE={record['he_dice']:.3f} "
                f"EX={record['ex_dice']:.3f} SE={record['se_dice']:.3f}) [{elapsed:.1f}s]"
            )
            if v_dice > best_dice:
                best_dice = v_dice
                save_segmentation_checkpoint(
                    best_ckpt_path,
                    stage=1,
                    epoch=ep + 1,
                    model=model,
                    optimizer=opt_s1,
                    scheduler=None,
                    scaler=scaler,
                    best_dice=best_dice,
                    history=history,
                    config=config,
                )
            save_segmentation_checkpoint(
                latest_ckpt_path,
                stage=1,
                epoch=ep + 1,
                model=model,
                optimizer=opt_s1,
                scheduler=None,
                scaler=scaler,
                best_dice=best_dice,
                history=history,
                config=config,
            )
        start_epoch = 0
        resume_state = None

    # Stage 2: Full joint fine-tuning with differential LRs
    if config.stage2_epochs > 0:
        tr_p, tot_p = unfreeze_all_unet(model)
        print(
            f"[Stage 2] Joint fine-tuning: training {tr_p:,} / {tot_p:,} params "
            f"(max {config.stage2_epochs} epochs)."
        )
        opt_s2 = torch.optim.AdamW(
            get_unet_parameter_groups(
                model,
                encoder_lr=config.encoder_lr,
                decoder_lr=config.decoder_lr,
                weight_decay=config.weight_decay,
            )
        )
        sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s2, T_max=max(1, config.stage2_epochs), eta_min=1e-6
        )
        if resume_state and resume_state.get("stage") == 2:
            opt_s2.load_state_dict(resume_state["optimizer_state_dict"])
            if resume_state.get("scheduler_state_dict"):
                sched_s2.load_state_dict(resume_state["scheduler_state_dict"])

        no_improve = 0
        s2_start = start_epoch if start_stage == 2 else 0
        for ep in range(s2_start, config.stage2_epochs):
            global_epoch += 1
            t0 = time.perf_counter()
            tr_loss = _train_segmentation_epoch(
                model,
                train_loader,
                opt_s2,
                criterion,
                device,
                scaler,
                amp_enabled,
                desc=f"Stage 2 {ep + 1}/{config.stage2_epochs}",
                show_progress=config.show_progress,
            )
            sched_s2.step()
            val_loss, val_m = evaluate_segmentation_loader(
                model, val_loader, device, criterion, threshold=config.threshold
            )
            elapsed = time.perf_counter() - t0
            v_dice = float(val_m["mean_dice"])
            v_iou = float(val_m["mean_iou"])
            record = {
                "epoch": global_epoch,
                "stage": 2,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(float(val_loss or 0.0), 5),
                "val_mean_dice": round(v_dice, 4),
                "val_mean_iou": round(v_iou, 4),
                "ma_dice": val_m["per_class"]["microaneurysms"]["dice"],
                "he_dice": val_m["per_class"]["hemorrhages"]["dice"],
                "ex_dice": val_m["per_class"]["hard_exudates"]["dice"],
                "se_dice": val_m["per_class"]["soft_exudates"]["dice"],
                "epoch_seconds": round(elapsed, 2),
            }
            history.append(record)
            print(
                f"Stage 2 Ep {ep + 1}/{config.stage2_epochs} | "
                f"train_loss={tr_loss:.4f} val_loss={float(val_loss or 0.0):.4f} "
                f"mean_dice={v_dice:.4f} (MA={record['ma_dice']:.3f} HE={record['he_dice']:.3f} "
                f"EX={record['ex_dice']:.3f} SE={record['se_dice']:.3f}) [{elapsed:.1f}s]"
            )
            if v_dice > best_dice:
                best_dice = v_dice
                no_improve = 0
                save_segmentation_checkpoint(
                    best_ckpt_path,
                    stage=2,
                    epoch=ep + 1,
                    model=model,
                    optimizer=opt_s2,
                    scheduler=sched_s2,
                    scaler=scaler,
                    best_dice=best_dice,
                    history=history,
                    config=config,
                )
            else:
                no_improve += 1

            save_segmentation_checkpoint(
                latest_ckpt_path,
                stage=2,
                epoch=ep + 1,
                model=model,
                optimizer=opt_s2,
                scheduler=sched_s2,
                scaler=scaler,
                best_dice=best_dice,
                history=history,
                config=config,
            )

            if no_improve >= config.early_stopping_patience:
                print(
                    f"[Stage 2] Early stopping after {ep + 1} epochs "
                    f"(best val_mean_dice={best_dice:.4f})."
                )
                break

    if best_ckpt_path.is_file():
        best_payload = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_payload["model_state_dict"])

    history_df = pd.DataFrame(history)
    eval_dir = Path(config.evaluation_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    history_df.to_csv(eval_dir / "training_history.csv", index=False)

    return model, history_df, best_ckpt_path


def export_segmentation_artifacts(
    model: PretrainedEncoderUNet,
    config: SegmentationTrainConfig,
    evaluation_report: Dict[str, Any],
    history_df: pd.DataFrame,
) -> Dict[str, str]:
    """
    Export clean U-Net state_dict weights and configuration for standalone & backend integration.
    Does not overwrite EfficientNet-B3 classification exports.
    """
    final_dir = Path(config.final_models_dir)
    eval_dir = Path(config.evaluation_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    weights_path = final_dir / "unet_best.pth"
    torch.save(model.state_dict(), weights_path)

    unet_config = {
        "architecture": "PretrainedEncoderUNet",
        "encoder_name": config.encoder_name,
        "num_classes": config.num_classes,
        "lesion_channels": list(LESION_CLASS_CHANNELS),
        "activation": "sigmoid",
        "default_threshold": config.threshold,
        "model_version": config.model_version,
        "preprocessing": get_segmentation_preprocessing_config(config.input_size),
        "training_config": asdict(config),
    }
    config_path = final_dir / "unet_config.json"
    config_path.write_text(json.dumps(unet_config, indent=2), encoding="utf-8")

    lesion_mapping = {
        str(idx): {
            "key": cls_name,
            "display_name": LESION_DISPLAY_NAMES[cls_name],
            "rgba": list(LESION_RGBA_COLORS[cls_name]),
        }
        for idx, cls_name in enumerate(LESION_CLASS_CHANNELS)
    }
    mapping_path = final_dir / "lesion_mapping.json"
    mapping_path.write_text(json.dumps(lesion_mapping, indent=2), encoding="utf-8")

    history_path = eval_dir / "training_history.csv"
    history_df.to_csv(history_path, index=False)

    report_path = eval_dir / "segmentation_evaluation_report.json"
    report_path.write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")

    return {
        "weights_path": str(weights_path),
        "unet_config_path": str(config_path),
        "lesion_mapping_path": str(mapping_path),
        "history_csv_path": str(history_path),
        "evaluation_report_path": str(report_path),
    }
