"""
Local CPU/GPU runner for RetinaAI Pretrained-Encoder ResNet34 U-Net lesion segmentation.

Usage:
  backend\\.venv\\Scripts\\python.exe -m ml.training.run_local_unet_training
  backend\\.venv\\Scripts\\python.exe -m ml.training.run_local_unet_training --smoke
"""

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from ml.architectures.unet import build_pretrained_unet, load_strict_unet_state_dict
from ml.evaluation.segmentation_metrics import (
    evaluate_segmentation_loader,
    save_lesion_metrics_bar_chart,
    save_qualitative_segmentation_grid,
    save_segmentation_training_curves,
)
from ml.inference.segmentation_inference import UNetSegmentationPipeline
from ml.preprocessing.segmentation_preprocessing import (
    JointSegmentationTransform,
    RetinalSegmentationDataset,
    create_segmentation_train_val_split,
    inspect_idrid_segmentation_split,
    load_multilabel_mask_array,
    precache_segmentation_split,
    preprocess_segmentation_pil,
)
from ml.training.train_segmentation import (
    SegmentationTrainConfig,
    build_segmentation_criterion,
    export_segmentation_artifacts,
    run_segmentation_training,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RetinaAI Pretrained-Encoder U-Net on IDRiD.")
    parser.add_argument("--smoke", action="store_true", help="Run fast 1+1 epoch smoke training.")
    parser.add_argument("--stage1-epochs", type=int, default=4)
    parser.add_argument("--stage2-epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    idrid_dir = repo_root / "A. Segmentation"
    out_root = repo_root / "ml" / "artifacts" / "unet"
    cache_dir = out_root / "cache"
    splits_dir = out_root / "splits"
    ckpt_dir = out_root / "checkpoints"
    final_dir = out_root / "final_models"
    eval_dir = out_root / "evaluation"
    pred_dir = out_root / "predictions"
    backend_weights_dir = repo_root / "backend" / "weights"

    for d in (cache_dir, splits_dir, ckpt_dir, final_dir, eval_dir, pred_dir, backend_weights_dir):
        d.mkdir(parents=True, exist_ok=True)

    stage1_epochs = 1 if args.smoke else args.stage1_epochs
    stage2_epochs = 1 if args.smoke else args.stage2_epochs
    batch_size = 2 if args.smoke else args.batch_size
    input_size = (512, 512)

    print("1. Auditing IDRiD A. Segmentation dataset...")
    train_full_df, train_audit = inspect_idrid_segmentation_split(
        idrid_dir, split="train", check_pixels=True
    )
    test_seg_df, test_audit = inspect_idrid_segmentation_split(
        idrid_dir, split="test", check_pixels=True
    )
    print(f"   Train images: {len(train_full_df)} | Held-out Test images: {len(test_seg_df)}")

    assert not train_audit["corrupted_images"] and not train_audit["corrupted_masks"]
    assert not train_audit["dimension_mismatches"]
    if test_audit["corrupted_images"] or test_audit["corrupted_masks"]:
        print(
            "   WARNING: Excluded corrupted test samples during pixel audit:",
            test_audit["corrupted_images"] + test_audit["corrupted_masks"],
        )
    assert len(train_full_df) > 0 and len(test_seg_df) > 0
    assert not test_audit["dimension_mismatches"]

    if args.smoke:
        train_full_df = train_full_df.head(8).reset_index(drop=True)
        test_seg_df = test_seg_df.head(2).reset_index(drop=True)

    train_split_csv = splits_dir / "train_split.csv"
    val_split_csv = splits_dir / "val_split.csv"
    if not args.smoke and train_split_csv.is_file() and val_split_csv.is_file():
        import pandas as pd
        train_df = pd.read_csv(train_split_csv)
        val_df = pd.read_csv(val_split_csv)
    else:
        train_df, val_df = create_segmentation_train_val_split(
            train_full_df=train_full_df,
            val_ratio=0.20,
            seed=42,
            output_dir=None if args.smoke else splits_dir,
            test_df=None if args.smoke else test_seg_df,
        )

    assert set(train_df["image_id"]).isdisjoint(set(val_df["image_id"]))
    assert set(train_df["image_id"]).isdisjoint(set(test_seg_df["image_id"]))
    assert set(val_df["image_id"]).isdisjoint(set(test_seg_df["image_id"]))

    print("2. Pre-caching 512x512 RGB images (BILINEAR) and 4-channel masks (NEAREST)...")
    train_ready = precache_segmentation_split(train_df, cache_dir / "train", target_size=input_size)
    val_ready = precache_segmentation_split(val_df, cache_dir / "val", target_size=input_size)
    test_ready = precache_segmentation_split(test_seg_df, cache_dir / "test", target_size=input_size)

    train_loader = DataLoader(
        RetinalSegmentationDataset(
            train_ready,
            input_size=input_size,
            transform=JointSegmentationTransform(input_size=input_size, is_train=True),
        ),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        RetinalSegmentationDataset(
            val_ready,
            input_size=input_size,
            transform=JointSegmentationTransform(input_size=input_size, is_train=False),
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        RetinalSegmentationDataset(
            test_ready,
            input_size=input_size,
            transform=JointSegmentationTransform(input_size=input_size, is_train=False),
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"3. Initializing PretrainedEncoderUNet(resnet34) on device={device} ...")
    model = build_pretrained_unet(encoder_name="resnet34", pretrained=True, num_classes=4)

    cfg = SegmentationTrainConfig(
        encoder_name="resnet34",
        input_size=input_size,
        num_classes=4,
        stage1_freeze_epochs=stage1_epochs,
        stage2_epochs=stage2_epochs,
        batch_size=batch_size,
        stage1_lr=1e-3,
        encoder_lr=1e-4,
        decoder_lr=5e-4,
        weight_decay=1e-4,
        bce_weight=0.5,
        dice_weight=0.5,
        use_tversky=False,
        max_pos_weight=20.0,
        threshold=0.5,
        early_stopping_patience=args.patience,
        seed=42,
        num_workers=0,
        persistent_workers=False,
        use_amp=torch.cuda.is_available(),
        show_progress=True,
        device=device.type,
        model_version="unet-resnet34-v1.0.0",
        checkpoints_dir=str(ckpt_dir),
        final_models_dir=str(final_dir),
        evaluation_dir=str(eval_dir),
        logs_dir=str(out_root / "logs"),
    )

    latest_ckpt = ckpt_dir / "latest_checkpoint.pth"
    resume_from = latest_ckpt if (args.resume and latest_ckpt.is_file()) else None

    t0 = time.perf_counter()
    model, history_df, best_ckpt = run_segmentation_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        train_df=train_ready,
        config=cfg,
        resume_from=resume_from,
    )
    train_seconds = time.perf_counter() - t0
    print(f"4. Training complete in {train_seconds:.1f}s (best_ckpt={best_ckpt}).")

    criterion = build_segmentation_criterion(train_ready, cfg, device)
    val_loss, val_metrics = evaluate_segmentation_loader(
        model, val_loader, device, criterion, threshold=cfg.threshold
    )
    test_loss, test_metrics = evaluate_segmentation_loader(
        model, test_loader, device, criterion, threshold=cfg.threshold
    )
    print(
        f"5. Validation -> loss={val_loss:.4f} mean_dice={val_metrics['mean_dice']:.4f} mean_iou={val_metrics['mean_iou']:.4f}\n"
        f"   Held-out Test -> loss={test_loss:.4f} mean_dice={test_metrics['mean_dice']:.4f} mean_iou={test_metrics['mean_iou']:.4f}"
    )

    save_segmentation_training_curves(history_df, eval_dir / "segmentation_training_curves.png")
    save_lesion_metrics_bar_chart(test_metrics["per_class"], eval_dir / "per_lesion_test_metrics.png")

    model.eval()
    qual_samples = []
    out_w, out_h = input_size
    with torch.inference_mode():
        for _, row in test_ready.head(4).iterrows():
            img_src = row["cached_image_path"] if Path(str(row["cached_image_path"])).is_file() else row["image_path"]
            with Image.open(img_src) as im:
                rgb_pil = im.convert("RGB").resize((out_w, out_h), Image.Resampling.BILINEAR)
                orig_rgb = np.asarray(rgb_pil, dtype=np.uint8)
            inp = preprocess_segmentation_pil(rgb_pil, input_size=input_size)
            logits = model(torch.from_numpy(inp).to(device, dtype=torch.float32))
            pred_bin = (torch.sigmoid(logits).squeeze(0).cpu().numpy() >= cfg.threshold).astype(np.float32)
            with np.load(row["cached_mask_path"]) as npz:
                gt_bin = npz["masks"].astype(np.float32)
            qual_samples.append((str(row["image_id"]), orig_rgb, gt_bin, pred_bin))
    save_qualitative_segmentation_grid(qual_samples, eval_dir / "qualitative_test_overlays.png")

    report = {
        "training_environment": {
            "device": device.type,
            "cpu_cores": int(torch.get_num_threads()),
            "total_train_seconds": round(train_seconds, 2),
        },
        "dataset_audit": {"train": train_audit, "test": test_audit},
        "validation_metrics": val_metrics,
        "heldout_test_metrics": test_metrics,
    }
    exported = export_segmentation_artifacts(
        model=model,
        config=cfg,
        evaluation_report=report,
        history_df=history_df,
    )

    weights_src = Path(exported["weights_path"])
    reload_model = build_pretrained_unet(encoder_name="resnet34", pretrained=False, num_classes=4)
    load_strict_unet_state_dict(reload_model, weights_src, device="cpu")

    seg_pipe = UNetSegmentationPipeline(
        weights_path=weights_src,
        encoder_name="resnet34",
        input_size=input_size,
        threshold=cfg.threshold,
        device="cpu",
        model_version=cfg.model_version,
    )
    sample_out = seg_pipe.predict_image(test_seg_df.iloc[0]["image_path"])
    seg_pipe.save_visualizations(sample_out, pred_dir, prefix=str(test_seg_df.iloc[0]["image_id"]))

    if not args.smoke:
        shutil.copy2(weights_src, backend_weights_dir / "unet_lesions.pth")
        shutil.copy2(Path(exported["unet_config_path"]), backend_weights_dir / "unet_config.json")
        shutil.copy2(Path(exported["lesion_mapping_path"]), backend_weights_dir / "lesion_mapping.json")
        print("6. Copied trained U-Net weights + config into backend/weights/unet_lesions.pth")

    print("Exported summary:", json.dumps(exported, indent=2))


if __name__ == "__main__":
    main()
