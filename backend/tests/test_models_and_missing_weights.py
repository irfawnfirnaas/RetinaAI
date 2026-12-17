from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from app.api.dependencies import (
    get_model_loader,
    get_screening_repository,
    get_settings_dep,
)
from app.core.config import Settings
from app.models.model_loader import ModelLoader
from tests.helpers import InMemoryScreeningRepository


def _create_sample_fundus(path) -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 210, size=(320, 320, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_model_loader_handles_missing_and_corrupt_weights(tmp_path):
    # Missing weights
    settings_missing = Settings(
        storage_dir=tmp_path / "storage",
        efficientnet_weights_path=tmp_path / "missing_eff.pth",
        unet_weights_path=tmp_path / "missing_unet.pth",
        model_device="cpu",
    )
    loader = ModelLoader()
    loader.load_all(settings_missing)
    assert loader.efficientnet_loaded is False
    assert loader.unet_loaded is False
    assert loader.gradcam_ready is False

    # Corrupt weights file
    bad_eff = tmp_path / "bad_eff.pth"
    bad_eff.write_bytes(b"corrupt-checkpoint-bytes")
    bad_unet = tmp_path / "bad_unet.pth"
    bad_unet.write_bytes(b"corrupt-unet-bytes")

    settings_corrupt = Settings(
        storage_dir=tmp_path / "storage",
        efficientnet_weights_path=bad_eff,
        unet_weights_path=bad_unet,
        model_device="cpu",
    )
    loader.load_all(settings_corrupt)
    assert loader.efficientnet_loaded is False
    assert loader.unet_loaded is False
    assert "Failed to load" in loader.efficientnet_message
    assert "Failed to load" in loader.unet_message


@pytest.mark.asyncio
async def test_full_pytorch_inference_pipeline_with_isolated_test_checkpoints(
    app_instance, async_client, tmp_path
):
    import timm
    import torch
    from app.models.unet import UNetArchitecture

    # Create isolated test-only checkpoints matching exact production architectures
    eff_path = tmp_path / "eff_test.pth"
    eff_model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=5)
    torch.save({"model_state_dict": eff_model.state_dict()}, eff_path)

    unet_path = tmp_path / "unet_test.pth"
    unet_model = UNetArchitecture(in_channels=3, out_channels=4)
    torch.save({"state_dict": unet_model.state_dict()}, unet_path)

    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        efficientnet_weights_path=eff_path,
        unet_weights_path=unet_path,
        model_device="cpu",
        model_version="test-effb3-unet-v1",
    )

    loader = ModelLoader()
    loader.load_all(test_settings)
    assert loader.efficientnet_loaded is True
    assert loader.unet_loaded is True
    assert loader.gradcam_ready is True

    repo = InMemoryScreeningRepository()
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings
    app_instance.dependency_overrides[get_model_loader] = lambda: loader

    # Upload valid fundus image through HTTP API
    buf = BytesIO()
    rng = np.random.default_rng(99)
    arr = rng.integers(40, 210, size=(320, 320, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")

    post_resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("fundus_test.png", buf.getvalue(), "image/png")},
    )
    assert post_resp.status_code == 202
    sid = post_resp.json()["screening_id"]

    rec_resp = await async_client.get(f"/api/v1/screenings/{sid}")
    assert rec_resp.status_code == 200
    rec = rec_resp.json()

    assert rec["status"] == "completed"
    assert rec["classification"]["predicted_grade"] in [0, 1, 2, 3, 4]
    probs = rec["classification"]["grade_probabilities"]
    assert set(probs.keys()) == {"0", "1", "2", "3", "4"}
    assert abs(sum(probs.values()) - 1.0) < 1e-3

    # Verify all 4 lesion masks + combined overlay + Grad-CAM assets are generated and servable
    seg = rec["lesion_segmentation"]
    assert seg["combined_overlay_url"] is not None
    for cls_name in ("microaneurysms", "hemorrhages", "hard_exudates", "soft_exudates"):
        assert seg["classes"][cls_name]["available"] is True
        mask_url = seg["classes"][cls_name]["mask_url"]
        assert mask_url is not None
        mask_resp = await async_client.get(mask_url)
        assert mask_resp.status_code == 200
        assert mask_resp.headers["content-type"] == "image/png"

    assert rec["grad_cam"]["available"] is True
    assert rec["processing_duration_seconds"] is not None and rec["processing_duration_seconds"] >= 0
    heat_resp = await async_client.get(rec["grad_cam"]["heatmap_url"])
    assert heat_resp.status_code == 200
    overlay_resp = await async_client.get(rec["grad_cam"]["overlay_url"])
    assert overlay_resp.status_code == 200

    # Verify user-selected target class Grad-CAM generation endpoint
    c3_resp = await async_client.get(f"/api/v1/screenings/{sid}/gradcam?target_class=3")
    assert c3_resp.status_code == 200
    c3_data = c3_resp.json()
    assert c3_data["available"] is True
    assert c3_data["target_class"] == 3
    assert (await async_client.get(c3_data["heatmap_url"])).status_code == 200


def test_pretrained_resnet34_unet_loader_and_config(tmp_path):
    import json
    import torch
    from app.models.unet import PretrainedEncoderUNet, UNetLesionSegmentor

    model = PretrainedEncoderUNet(encoder_name="resnet34", num_classes=4)
    weights_path = tmp_path / "unet_best.pth"
    torch.save(model.state_dict(), weights_path)
    (tmp_path / "unet_config.json").write_text(
        json.dumps(
            {
                "model_version": "unet-resnet34-v1.0.0",
                "default_threshold": 0.45,
                "preprocessing": {"input_size": [512, 512]},
            }
        ),
        encoding="utf-8",
    )

    segmentor = UNetLesionSegmentor(num_classes=4, device="cpu")
    segmentor.load_weights(weights_path)
    assert segmentor.loaded is True
    assert segmentor.arch_name == "unet-resnet34"
    assert segmentor.model_version == "unet-resnet34-v1.0.0"
    assert segmentor.default_threshold == pytest.approx(0.45)

    masks = segmentor.predict_masks(
        np.zeros((1, 3, 512, 512), dtype=np.float32),
        output_size=(320, 240),
    )
    assert set(masks.keys()) == {"microaneurysms", "hemorrhages", "hard_exudates", "soft_exudates"}
    for m in masks.values():
        assert m.shape == (240, 320)
