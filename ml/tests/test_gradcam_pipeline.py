from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from ml.architectures.efficientnet import build_efficientnet_b3
from ml.inference.gradcam import GradCamExplainer


def test_gradcam_preserves_dimensions_and_weights_and_supports_target_class(tmp_path: Path) -> None:
    model = build_efficientnet_b3(pretrained=False, num_classes=5)
    model.eval()
    before_weights = {k: v.clone().detach() for k, v in model.state_dict().items()}

    img_path = tmp_path / "fundus_rect.png"
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    rgb[60:180, 80:240, 0] = 200
    rgb[80:160, 100:220, 1] = 110
    Image.fromarray(rgb, mode="RGB").save(img_path)

    explainer = GradCamExplainer(model=model, target_layer_name="conv_head", device="cpu")
    res_auto = explainer.explain_image(img_path, target_class=None)
    res_c4 = explainer.explain_image(img_path, target_class=4)

    assert res_auto["original_size"] == [320, 240]
    assert res_auto["heatmap_array"].shape == (240, 320)
    assert res_c4["heatmap_array"].shape == (240, 320)
    assert res_c4["target_class"] == 4
    assert 0.0 <= float(res_auto["heatmap_array"].min()) <= float(res_auto["heatmap_array"].max()) <= 1.0

    # Verify classifier weights were never mutated
    for k, v in model.state_dict().items():
        assert torch.equal(before_weights[k], v), f"Weight mutated on {k}"

    saved = explainer.save_outputs(res_auto, tmp_path / "cam_out", prefix="sample")
    assert Path(saved["heatmap_path"]).is_file()
    assert Path(saved["overlay_path"]).is_file()


def test_gradcam_against_trained_checkpoint_if_present(tmp_path: Path) -> None:
    weights = Path("backend/weights/efficientnet_b3_dr.pth")
    if not weights.is_file():
        pytest.skip("Trained EfficientNet-B3 checkpoint not present locally.")

    img_path = tmp_path / "sample_ret.jpg"
    arr = np.full((300, 400, 3), 120, dtype=np.uint8)
    arr[100:200, 120:280, 0] = 210
    Image.fromarray(arr, mode="RGB").save(img_path)

    explainer = GradCamExplainer.from_weights(weights, device="cpu")
    res = explainer.explain_image(img_path, target_class=2)
    assert res["target_class"] == 2
    assert res["target_layer"] == "conv_head"
    assert res["original_size"] == [400, 300]
    assert len(res["grade_probabilities"]) == 5


def test_unified_pipeline_graceful_missing_and_full_outputs(tmp_path: Path) -> None:
    from ml.architectures.unet import build_pretrained_unet
    from ml.inference.unified_pipeline import RetinaAIUnifiedPipeline

    eff_w = tmp_path / "eff.pth"
    unet_w = tmp_path / "unet.pth"
    torch.save(build_efficientnet_b3(pretrained=False, num_classes=5).state_dict(), eff_w)
    torch.save(build_pretrained_unet("resnet34", pretrained=False, num_classes=4).state_dict(), unet_w)

    img_path = tmp_path / "fundus.png"
    Image.fromarray(np.full((240, 320, 3), 140, dtype=np.uint8), mode="RGB").save(img_path)

    # Missing segmentation weights handled cleanly
    partial = RetinaAIUnifiedPipeline(efficientnet_weights_path=eff_w, device="cpu")
    p_out = partial.predict(img_path)
    assert p_out["classification"]["available"] is True
    assert p_out["grad_cam"]["available"] is True
    assert p_out["lesion_segmentation"]["available"] is False

    # Full unified inference
    full = RetinaAIUnifiedPipeline(
        efficientnet_weights_path=eff_w,
        unet_weights_path=unet_w,
        device="cpu",
    )
    f_out = full.predict(img_path, gradcam_target_class=1, output_dir=tmp_path / "out", prefix="u1")
    assert f_out["classification"]["available"] is True
    assert f_out["grad_cam"]["target_class"] == 1
    assert f_out["lesion_segmentation"]["available"] is True
    assert Path(f_out["grad_cam"]["overlay_path"]).is_file()
    assert Path(f_out["lesion_segmentation"]["combined_overlay_path"]).is_file()
