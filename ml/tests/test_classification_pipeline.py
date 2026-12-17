import ast
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.models.efficientnet import EfficientNetDRClassifier
from app.services.image_service import ImageService
from ml.architectures.efficientnet import (
    build_efficientnet_b3,
    freeze_backbone,
    unfreeze_partial_backbone,
    verify_efficientnet_architecture,
    verify_frozen_backbone,
)
from ml.evaluation.classification_metrics import (
    compute_classification_metrics,
    evaluate_model_on_loader,
    inspect_idrid_disease_grading,
    save_confusion_matrix_plot,
    save_per_class_metrics_plot,
    save_training_curves,
)
from ml.inference.classification_inference import EfficientNetInferencePipeline
from ml.preprocessing.image_preprocessing import (
    RetinalClassificationDataset,
    build_classification_transforms,
    create_stratified_splits,
    inspect_classification_dataset,
    precache_split_images,
)
from ml.preprocessing.preprocessing import preprocess_image_file
from ml.training.train_classification import (
    ClassificationTrainConfig,
    export_classification_artifacts,
    run_two_stage_training,
)


def _make_synthetic_aptos_dir(root: Path, count_per_grade: int = 4) -> tuple[Path, Path]:
    img_dir = root / "train_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

    rows = []
    for grade in range(5):
        for idx in range(count_per_grade):
            img_id = f"img_g{grade}_{idx}"
            arr = rng.integers(30, 210, size=(320, 320, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(img_dir / f"{img_id}.png")
            rows.append({"id_code": img_id, "diagnosis": grade})

    # Add one missing image and one corrupted image to verify filtering
    (img_dir / "corrupt_0.png").write_bytes(b"not-an-image")
    rows.append({"id_code": "corrupt_0", "diagnosis": 1})
    rows.append({"id_code": "missing_0", "diagnosis": 2})

    csv_path = root / "train.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path, img_dir


def test_preprocessing_matches_backend_exactly(tmp_path):
    img_path = tmp_path / "fundus.png"
    rng = np.random.default_rng(11)
    arr = rng.integers(10, 240, size=(420, 560, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(img_path)

    ml_arr = preprocess_image_file(img_path)
    backend_arr = ImageService.preprocess_for_model(img_path, target_size=(300, 300))

    assert ml_arr.shape == (1, 3, 300, 300)
    assert np.allclose(ml_arr, backend_arr, atol=1e-6)


def test_dataset_inspection_and_zero_leakage_splits(tmp_path):
    csv_path, img_dir = _make_synthetic_aptos_dir(tmp_path, count_per_grade=4)
    clean_df, report = inspect_classification_dataset(csv_path, img_dir)

    assert report["valid_images"] == 20
    assert report["missing_images_count"] == 1
    assert report["corrupted_images_count"] == 1

    splits_dir = tmp_path / "splits"
    train_df, val_df, test_df = create_stratified_splits(
        clean_df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42, output_dir=splits_dir
    )
    assert len(train_df) + len(val_df) + len(test_df) == 20
    assert (splits_dir / "train_split.csv").is_file()
    assert (splits_dir / "val_split.csv").is_file()
    assert (splits_dir / "test_split.csv").is_file()


def test_classification_smoke_training_resume_export_and_backend_load(tmp_path):
    csv_path, img_dir = _make_synthetic_aptos_dir(tmp_path, count_per_grade=4)
    clean_df, report = inspect_classification_dataset(csv_path, img_dir)
    train_df, val_df, test_df = create_stratified_splits(clean_df, seed=42)

    train_ds = RetinalClassificationDataset(
        train_df, transform=build_classification_transforms(is_train=True)
    )
    val_ds = RetinalClassificationDataset(
        val_df, transform=build_classification_transforms(is_train=False)
    )
    test_ds = RetinalClassificationDataset(
        test_df, transform=build_classification_transforms(is_train=False)
    )

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0)

    # pretrained=False for offline local smoke test; Colab notebook uses pretrained=True
    model = build_efficientnet_b3(num_classes=5, pretrained=False)
    verify_efficientnet_architecture(model)

    cfg = ClassificationTrainConfig(
        stage1_epochs=1,
        stage2_epochs=1,
        stage2_unfreeze_blocks=2,
        target_stage1_qwk=0.99,  # Force Stage 2 trigger in smoke test
        batch_size=4,
        num_workers=0,
        persistent_workers=False,
        use_amp=False,
        show_progress=False,
        device="cpu",
        checkpoints_dir=str(tmp_path / "ckpts"),
        final_models_dir=str(tmp_path / "final_models"),
        evaluation_dir=str(tmp_path / "eval"),
        logs_dir=str(tmp_path / "logs"),
    )

    trained_model, history_df, best_ckpt = run_two_stage_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        train_df=train_df,
        config=cfg,
    )
    assert len(history_df) == 2
    assert best_ckpt.is_file()
    latest_ckpt = tmp_path / "ckpts" / "latest_checkpoint.pth"
    assert latest_ckpt.is_file()

    # Verify resume capability for an extra Stage 2 epoch
    cfg_resume = ClassificationTrainConfig(
        stage1_epochs=1,
        stage2_epochs=2,
        stage2_unfreeze_blocks=2,
        target_stage1_qwk=0.99,
        batch_size=4,
        num_workers=0,
        persistent_workers=False,
        use_amp=False,
        show_progress=False,
        device="cpu",
        checkpoints_dir=str(tmp_path / "ckpts"),
        final_models_dir=str(tmp_path / "final_models"),
        evaluation_dir=str(tmp_path / "eval"),
        logs_dir=str(tmp_path / "logs"),
    )
    trained_model, history_resumed, _ = run_two_stage_training(
        model=build_efficientnet_b3(num_classes=5, pretrained=False),
        train_loader=train_loader,
        val_loader=val_loader,
        train_df=train_df,
        config=cfg_resume,
        resume_from=latest_ckpt,
    )
    assert len(history_resumed) == 3

    _, test_metrics, y_true, y_prob = evaluate_model_on_loader(
        trained_model, test_loader, trained_model.classifier.weight.device
    )
    assert "quadratic_weighted_kappa" in test_metrics
    assert len(test_metrics["confusion_matrix"]) == 5

    save_training_curves(history_resumed, tmp_path / "eval" / "training_curves.png")
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"], tmp_path / "eval" / "confusion_matrix.png"
    )
    save_per_class_metrics_plot(
        test_metrics["per_class"], tmp_path / "eval" / "per_class_metrics.png"
    )

    exported = export_classification_artifacts(
        model=trained_model,
        config=cfg_resume,
        evaluation_report={"dataset": report, "test_metrics": test_metrics},
        history_df=history_resumed,
    )
    weights_path = Path(exported["weights_path"])
    assert weights_path.is_file()
    assert (tmp_path / "final_models" / "efficientnet_config.json").is_file()
    assert (tmp_path / "final_models" / "class_mapping.json").is_file()
    assert (tmp_path / "final_models" / "preprocessing.py").is_file()
    assert (tmp_path / "final_models" / "classification_inference.py").is_file()

    # Verify standalone inference pipeline
    infer = EfficientNetInferencePipeline(weights_path=weights_path, device="cpu")
    pred = infer.predict_image(test_df.iloc[0]["image_path"])
    assert pred["predicted_grade"] in [0, 1, 2, 3, 4]
    assert len(pred["grade_probabilities"]) == 5
    assert abs(sum(pred["grade_probabilities"].values()) - 1.0) < 1e-3

    # Verify EXACT FastAPI backend loader loads exported weights strictly
    backend_classifier = EfficientNetDRClassifier(num_classes=5, device="cpu")
    backend_classifier.load_weights(weights_path)
    assert backend_classifier.loaded is True
    backend_out = backend_classifier.predict(preprocess_image_file(test_df.iloc[0]["image_path"]))
    assert backend_out.predicted_grade == pred["predicted_grade"]
    assert backend_out.grade_probabilities == pred["grade_probabilities"]


def test_idrid_inspector_reports_missing_directory_honestly(tmp_path):
    compatible, df, report = inspect_idrid_disease_grading(tmp_path / "nonexistent_idrid")
    assert compatible is False
    assert df is None
    assert report["status"] == "missing_directory"


def test_colab_notebook_structure_and_python_syntax():
    nb_path = REPO_ROOT / "ml" / "notebooks" / "RetinaAI_EfficientNet_B3_Classification.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 21

    def_idx = None
    call_idx = None
    for idx, cell in enumerate(code_cells):
        src_lines = [
            line for line in cell["source"] if not line.lstrip().startswith("!")
        ]
        code = "".join(src_lines)
        ast.parse(code, filename=f"cell_{idx + 1}.py")
        if "def download_and_validate_aptos(" in code:
            def_idx = idx
        if "download_and_validate_aptos(APTOS_DIR" in code:
            call_idx = idx

    assert def_idx is not None, "Definition cell for download_and_validate_aptos missing"
    assert call_idx is not None, "Call to download_and_validate_aptos missing"
    assert def_idx < call_idx, "Definition cell must precede APTOS download cell"


def test_frozen_backbone_gradients_partial_unfreeze_and_conditional_stage2(tmp_path):
    import torch
    import torch.nn as nn

    # 1. Model initialization & frozen verification
    model = build_efficientnet_b3(num_classes=5, pretrained=False)
    verify_efficientnet_architecture(model)
    trainable_s1, total_s1 = freeze_backbone(model)
    verify_frozen_backbone(model)
    assert trainable_s1 < total_s1

    # 2. Single-batch forward & gradient verification (Stage 1)
    x = torch.randn(2, 3, 300, 300)
    y = torch.tensor([0, 2], dtype=torch.long)
    criterion = nn.CrossEntropyLoss()

    model.zero_grad(set_to_none=True)
    logits = model(x)
    assert logits.shape == (2, 5)
    criterion(logits, y).backward()

    backbone_grads = [
        n for n, p in model.named_parameters()
        if not n.startswith("classifier.") and p.grad is not None
    ]
    head_grads = [
        n for n, p in model.named_parameters()
        if n.startswith("classifier.") and p.grad is not None
    ]
    assert backbone_grads == []
    assert len(head_grads) > 0

    # 3. Partial unfreeze verification (early stem/blocks remain frozen, final blocks + head get grads)
    trainable_s2, _ = unfreeze_partial_backbone(model, num_final_blocks=2)
    assert trainable_s2 > trainable_s1
    assert model.conv_stem.weight.requires_grad is False
    assert model.blocks[0][0].conv_dw.weight.requires_grad is False
    assert model.conv_head.weight.requires_grad is True
    assert model.classifier.weight.requires_grad is True

    model.zero_grad(set_to_none=True)
    criterion(model(x), y).backward()
    assert model.conv_stem.weight.grad is None
    assert model.conv_head.weight.grad is not None
    assert model.classifier.weight.grad is not None

    # 4. Conditional Stage 2 skipped automatically when Stage 1 meets target_stage1_qwk
    csv_path, img_dir = _make_synthetic_aptos_dir(tmp_path, count_per_grade=4)
    clean_df, _ = inspect_classification_dataset(csv_path, img_dir, show_progress=False)
    train_df, val_df, _ = create_stratified_splits(clean_df, seed=42)
    val_cached = precache_split_images(val_df, tmp_path / "cache_val", size=(300, 300), show_progress=False)
    assert np.allclose(
        preprocess_image_file(val_df.iloc[0]["image_path"]),
        preprocess_image_file(val_cached.iloc[0]["image_path"]),
        atol=1e-6,
    )

    tr_loader = DataLoader(
        RetinalClassificationDataset(train_df, build_classification_transforms(is_train=False)),
        batch_size=4,
        num_workers=0,
    )
    va_loader = DataLoader(
        RetinalClassificationDataset(val_cached, build_classification_transforms(is_train=False)),
        batch_size=4,
        num_workers=0,
    )

    cfg_skip = ClassificationTrainConfig(
        stage1_epochs=1,
        stage2_epochs=3,
        target_stage1_qwk=-1.0,  # Guaranteed to be met -> Stage 2 must be skipped
        force_stage2=False,
        num_workers=0,
        persistent_workers=False,
        use_amp=False,
        show_progress=False,
        device="cpu",
        checkpoints_dir=str(tmp_path / "ckpts_skip"),
        final_models_dir=str(tmp_path / "final_skip"),
        evaluation_dir=str(tmp_path / "eval_skip"),
        logs_dir=str(tmp_path / "logs_skip"),
    )
    _, hist_skip, _ = run_two_stage_training(
        build_efficientnet_b3(num_classes=5, pretrained=False),
        tr_loader,
        va_loader,
        train_df,
        cfg_skip,
    )
    assert len(hist_skip) == 1
    assert list(hist_skip["stage"]) == [1]
