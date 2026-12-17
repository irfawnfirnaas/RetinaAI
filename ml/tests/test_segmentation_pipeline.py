import ast
import builtins
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader

from ml.architectures.unet import (
    LESION_CLASS_CHANNELS,
    build_pretrained_unet,
    freeze_encoder,
    load_strict_unet_state_dict,
    verify_frozen_encoder,
    verify_unet_architecture,
)
from ml.evaluation.segmentation_metrics import (
    compute_segmentation_metrics_from_counts,
    evaluate_segmentation_loader,
)
from ml.inference.segmentation_inference import UNetSegmentationPipeline
from ml.preprocessing.segmentation_preprocessing import (
    JointSegmentationTransform,
    RetinalSegmentationDataset,
    create_segmentation_train_val_split,
    inspect_idrid_segmentation_split,
    load_multilabel_mask_array,
    precache_segmentation_split,
)
from ml.training.segmentation_losses import (
    CombinedBCEDiceLoss,
    compute_lesion_pos_weights,
)
from ml.training.train_segmentation import (
    SegmentationTrainConfig,
    export_segmentation_artifacts,
    run_segmentation_training,
)


def _create_synthetic_idrid_dataset(root: Path, n_train: int = 8, n_test: int = 2) -> None:
    """Create a realistic miniature IDRiD A. Segmentation tree with overlapping masks and missing SE."""
    for split_folder, count, start_idx in (
        ("a. Training Set", n_train, 1),
        ("b. Testing Set", n_test, n_train + 1),
    ):
        img_dir = root / "1. Original Images" / split_folder
        gt_base = root / "2. All Segmentation Groundtruths" / split_folder
        img_dir.mkdir(parents=True, exist_ok=True)
        lesion_folders = {
            "1. Microaneurysms": "_MA.tif",
            "2. Haemorrhages": "_HE.tif",
            "3. Hard Exudates": "_EX.tif",
            "4. Soft Exudates": "_SE.tif",
        }
        for folder in lesion_folders:
            (gt_base / folder).mkdir(parents=True, exist_ok=True)

        for offset in range(count):
            idx = start_idx + offset
            stem = f"IDRiD_{idx:02d}"
            rgb = np.zeros((128, 128, 3), dtype=np.uint8)
            rgb[:, :, 0] = 180
            rgb[:, :, 1] = 80
            rgb[:, :, 2] = 60
            Image.fromarray(rgb, mode="RGB").save(img_dir / f"{stem}.jpg")

            # MA: overlapping corner dot
            ma = np.zeros((128, 128), dtype=np.uint8)
            ma[20:28, 20:28] = 1
            Image.fromarray(ma, mode="L").save(gt_base / "1. Microaneurysms" / f"{stem}_MA.tif")

            # HE: overlaps MA intentionally on pixels (24:28, 24:28)
            he = np.zeros((128, 128), dtype=np.uint8)
            he[24:40, 24:40] = 1
            Image.fromarray(he, mode="L").save(gt_base / "2. Haemorrhages" / f"{stem}_HE.tif")

            # EX: separate region
            ex = np.zeros((128, 128), dtype=np.uint8)
            ex[70:88, 70:88] = 1
            Image.fromarray(ex, mode="L").save(gt_base / "3. Hard Exudates" / f"{stem}_EX.tif")

            # SE: present on half the images (missing files treated as valid all-zero masks)
            if offset % 2 == 0:
                se = np.zeros((128, 128), dtype=np.uint8)
                se[85:100, 25:45] = 1
                Image.fromarray(se, mode="L").save(gt_base / "4. Soft Exudates" / f"{stem}_SE.tif")


def test_real_idrid_segmentation_workspace_inspection_if_present() -> None:
    """Verify the actual IDRiD dataset in workspace without assuming missing SE masks are errors."""
    idrid_root = Path("A. Segmentation")
    if not (idrid_root / "1. Original Images").is_dir():
        pytest.skip("Workspace IDRiD A. Segmentation folder not present.")

    train_df, train_audit = inspect_idrid_segmentation_split(
        idrid_root, split="train", check_pixels=False
    )
    test_df, test_audit = inspect_idrid_segmentation_split(
        idrid_root, split="test", check_pixels=False
    )

    assert len(train_df) == 54
    assert len(test_df) == 27
    assert train_audit["corrupted_images"] == []
    assert train_audit["corrupted_masks"] == []
    assert train_audit["dimension_mismatches"] == []
    assert test_audit["dimension_mismatches"] == []
    assert train_audit["lesion_mask_files_present"]["soft_exudates"] == 26
    assert train_audit["absent_masks_treated_as_zero"]["soft_exudates"] == 28


def test_synthetic_idrid_overlap_missing_mask_and_nearest_alignment(tmp_path: Path) -> None:
    ds_root = tmp_path / "A. Segmentation"
    _create_synthetic_idrid_dataset(ds_root, n_train=8, n_test=2)

    train_full_df, audit = inspect_idrid_segmentation_split(ds_root, split="train", check_pixels=True)
    test_df, _ = inspect_idrid_segmentation_split(ds_root, split="test", check_pixels=True)

    assert len(train_full_df) == 8
    assert audit["overlapping_lesion_images"] == 8
    assert audit["absent_masks_treated_as_zero"]["soft_exudates"] == 4

    train_df, val_df = create_segmentation_train_val_split(
        train_full_df, val_ratio=0.25, seed=42, output_dir=tmp_path / "splits", test_df=test_df
    )
    assert set(train_df["image_id"]).isdisjoint(set(val_df["image_id"]))
    assert set(train_df["image_id"]).isdisjoint(set(test_df["image_id"]))

    # Verify nearest-neighbor resizing keeps strict binary {0.0, 1.0} masks and spatial alignment
    mask_arr = load_multilabel_mask_array(train_df.iloc[0], target_size=(64, 64))
    assert mask_arr.shape == (4, 64, 64)
    assert set(np.unique(mask_arr).tolist()).issubset({0.0, 1.0})

    aug_tx = JointSegmentationTransform(input_size=(64, 64), is_train=True)
    with Image.open(train_df.iloc[0]["image_path"]) as im:
        img_t, mask_t = aug_tx(im.convert("RGB"), mask_arr)
    assert img_t.shape == (3, 64, 64)
    assert mask_t.shape == (4, 64, 64)
    assert set(torch.unique(mask_t).tolist()).issubset({0.0, 1.0})


def test_pretrained_unet_forward_freeze_and_gradients() -> None:
    model = build_pretrained_unet(encoder_name="resnet34", pretrained=False, num_classes=4)
    summary = verify_unet_architecture(model, num_classes=4)
    assert summary["num_classes"] == 4
    assert summary["lesion_channels"] == list(LESION_CLASS_CHANNELS)

    trainable_frozen, total = freeze_encoder(model)
    verify_frozen_encoder(model)
    assert 0 < trainable_frozen < total

    x = torch.randn(2, 3, 128, 128)
    y = (torch.rand(2, 4, 128, 128) > 0.85).to(dtype=torch.float32)
    criterion = CombinedBCEDiceLoss(pos_weight=torch.tensor([5.0, 3.0, 3.0, 4.0]))

    model.zero_grad(set_to_none=True)
    logits = model(x)
    assert logits.shape == (2, 4, 128, 128)

    loss = criterion(logits, y)
    loss.backward()

    enc_grads = [
        n for n, p in model.named_parameters()
        if n.startswith(("stem.", "layer")) and p.grad is not None
    ]
    dec_grads = [
        n for n, p in model.named_parameters()
        if n.startswith(("decoder", "segmentation_head")) and p.grad is not None
    ]
    assert len(enc_grads) == 0
    assert len(dec_grads) > 0


def test_per_lesion_metrics_exclude_background() -> None:
    tp = np.array([10.0, 20.0, 0.0, 5.0])
    fp = np.array([10.0, 0.0, 5.0, 5.0])
    fn = np.array([0.0, 20.0, 5.0, 5.0])
    metrics = compute_segmentation_metrics_from_counts(tp, fp, fn)

    # Channel 0 (MA): Dice = 20 / (20 + 10 + 0) = 0.6667, IoU = 10/20 = 0.5, Prec = 0.5, Rec = 1.0
    ma = metrics["per_class"]["microaneurysms"]
    assert ma["dice"] == pytest.approx(0.6667, abs=1e-3)
    assert ma["iou"] == pytest.approx(0.5, abs=1e-3)
    assert ma["precision"] == pytest.approx(0.5, abs=1e-3)
    assert ma["recall"] == pytest.approx(1.0, abs=1e-3)
    assert metrics["per_class"]["hard_exudates"]["dice"] == 0.0


def test_segmentation_smoke_train_resume_export_and_inference(tmp_path: Path) -> None:
    ds_root = tmp_path / "A. Segmentation"
    _create_synthetic_idrid_dataset(ds_root, n_train=6, n_test=2)

    train_full_df, train_audit = inspect_idrid_segmentation_split(ds_root, split="train", check_pixels=True)
    test_df, test_audit = inspect_idrid_segmentation_split(ds_root, split="test", check_pixels=True)
    train_df, val_df = create_segmentation_train_val_split(train_full_df, val_ratio=0.33, seed=42)

    target_hw = (64, 64)
    train_cached = precache_segmentation_split(train_df, tmp_path / "cache_train", target_size=target_hw, show_progress=False)
    val_cached = precache_segmentation_split(val_df, tmp_path / "cache_val", target_size=target_hw, show_progress=False)
    test_cached = precache_segmentation_split(test_df, tmp_path / "cache_test", target_size=target_hw, show_progress=False)

    train_loader = DataLoader(
        RetinalSegmentationDataset(train_cached, input_size=target_hw, transform=JointSegmentationTransform(target_hw, is_train=True)),
        batch_size=2,
        shuffle=True,
    )
    val_loader = DataLoader(
        RetinalSegmentationDataset(val_cached, input_size=target_hw, transform=JointSegmentationTransform(target_hw, is_train=False)),
        batch_size=2,
        shuffle=False,
    )
    test_loader = DataLoader(
        RetinalSegmentationDataset(test_cached, input_size=target_hw, transform=JointSegmentationTransform(target_hw, is_train=False)),
        batch_size=2,
        shuffle=False,
    )

    cfg = SegmentationTrainConfig(
        encoder_name="resnet34",
        input_size=target_hw,
        stage1_freeze_epochs=1,
        stage2_epochs=1,
        batch_size=2,
        use_amp=False,
        show_progress=False,
        device="cpu",
        checkpoints_dir=str(tmp_path / "ckpt"),
        final_models_dir=str(tmp_path / "final"),
        evaluation_dir=str(tmp_path / "eval"),
        logs_dir=str(tmp_path / "logs"),
    )

    model = build_pretrained_unet("resnet34", pretrained=False, num_classes=4)
    pos_w = compute_lesion_pos_weights(train_cached, num_classes=4)
    assert pos_w.shape == (4,)

    trained_model, history_df, best_ckpt = run_segmentation_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        train_df=train_cached,
        config=cfg,
    )
    assert len(history_df) == 2
    assert best_ckpt.is_file()
    assert (Path(cfg.checkpoints_dir) / "latest_checkpoint.pth").is_file()

    # Resume from latest checkpoint and run 1 additional Stage 2 epoch
    cfg.stage2_epochs = 2
    resumed_model, history2_df, _ = run_segmentation_training(
        model=build_pretrained_unet("resnet34", pretrained=False, num_classes=4),
        train_loader=train_loader,
        val_loader=val_loader,
        train_df=train_cached,
        config=cfg,
        resume_from=Path(cfg.checkpoints_dir) / "latest_checkpoint.pth",
    )
    assert len(history2_df) == 3

    _, test_metrics = evaluate_segmentation_loader(resumed_model, test_loader, torch.device("cpu"))
    exported = export_segmentation_artifacts(
        model=resumed_model,
        config=cfg,
        evaluation_report={"train_audit": train_audit, "test_audit": test_audit, "test_metrics": test_metrics},
        history_df=history2_df,
    )
    weights_path = Path(exported["weights_path"])
    assert weights_path.is_file()
    assert Path(exported["unet_config_path"]).is_file()
    assert Path(exported["lesion_mapping_path"]).is_file()

    # Strict reload + standalone inference
    reloaded = build_pretrained_unet("resnet34", pretrained=False, num_classes=4)
    load_strict_unet_state_dict(reloaded, weights_path, device="cpu")

    pipeline = UNetSegmentationPipeline(
        weights_path=weights_path,
        encoder_name="resnet34",
        input_size=target_hw,
        threshold=0.5,
        device="cpu",
    )
    pred = pipeline.predict_image(test_df.iloc[0]["image_path"])
    assert pred["probability_maps"].shape == (4, 128, 128)
    assert float(pred["probability_maps"].min()) >= 0.0
    assert float(pred["probability_maps"].max()) <= 1.0
    assert set(pred["binary_masks"].keys()) == set(LESION_CLASS_CHANNELS)

    saved_viz = pipeline.save_visualizations(pred, tmp_path / "viz", prefix="sample")
    assert Path(saved_viz["combined_overlay_path"]).is_file()


def test_unet_colab_notebook_structure_and_python_syntax() -> None:
    nb_path = Path("ml/notebooks/RetinaAI_UNet_Lesion_Segmentation.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 14

    all_lines = []
    for cell in code_cells:
        src = "".join(cell["source"])
        cleaned = "\n".join(
            line for line in src.splitlines() if not line.lstrip().startswith(("!", "%"))
        )
        ast.parse(cleaned)
        all_lines.append(cleaned)

    tree = ast.parse("\n\n".join(all_lines))
    assigned = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    defs = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    imps = {
        a.asname or a.name.split(".")[0]
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in n.names
    }
    loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    known = assigned | defs | imps | set(dir(builtins)) | {"display", "__file__"}
    assert loaded - known == set()
