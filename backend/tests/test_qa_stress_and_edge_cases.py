import asyncio
from io import BytesIO
import time

import numpy as np
from PIL import Image
import pytest

from app.api.dependencies import (
    get_model_loader,
    get_prediction_service,
    get_screening_repository,
    get_settings_dep,
)
from app.core.config import Settings
from app.models.model_loader import ModelLoader
from app.services.prediction_service import PredictionService
from tests.helpers import InMemoryScreeningRepository, make_test_settings


def _png_bytes(w: int = 320, h: int = 320) -> bytes:
    buf = BytesIO()
    rng = np.random.default_rng(12)
    arr = rng.integers(40, 210, size=(h, w, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_rejects_empty_and_oversized_files(app_instance, async_client, tmp_path):
    repo = InMemoryScreeningRepository()
    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        max_upload_size_mb=1,
        efficientnet_weights_path=tmp_path / "missing_eff.pth",
        unet_weights_path=tmp_path / "missing_unet.pth",
        model_device="cpu",
    )
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings

    # Empty 0-byte upload
    empty_resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_resp.status_code == 400

    # Oversized > 1 MB upload
    big_bytes = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (1024 * 1024 + 512))
    big_resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("huge.png", big_bytes, "image/png")},
    )
    assert big_resp.status_code == 413


@pytest.mark.asyncio
async def test_inference_exception_marks_screening_failed_without_crashing(
    app_instance, async_client, tmp_path
):
    repo = InMemoryScreeningRepository()
    test_settings = make_test_settings(tmp_path)

    class FailingPredictionService:
        def run_screening_inference(self, screening_id, image_path):
            raise RuntimeError("Simulated inference crash")

    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings
    app_instance.dependency_overrides[get_prediction_service] = lambda: FailingPredictionService()

    post_resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("ret.png", _png_bytes(), "image/png")},
    )
    assert post_resp.status_code == 202
    sid = post_resp.json()["screening_id"]

    rec = (await async_client.get(f"/api/v1/screenings/{sid}")).json()
    assert rec["status"] == "failed"
    assert rec["error_message"] is not None
    assert rec["classification"] is None


@pytest.mark.asyncio
async def test_db_unavailable_returns_503(app_instance, async_client, tmp_path):
    from app.database.repositories.screening_repository import ScreeningRepository

    test_settings = make_test_settings(tmp_path)
    app_instance.dependency_overrides[get_screening_repository] = lambda: ScreeningRepository(None)
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings

    list_resp = await async_client.get("/api/v1/screenings")
    assert list_resp.status_code == 503

    upload_resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("ret.png", _png_bytes(), "image/png")},
    )
    assert upload_resp.status_code == 503


@pytest.mark.asyncio
async def test_concurrent_requests_single_model_instance_and_nonblocking_health(
    app_instance, async_client, tmp_path
):
    import timm
    import torch
    from app.models.unet import PretrainedEncoderUNet

    eff_path = tmp_path / "eff.pth"
    torch.save(timm.create_model("efficientnet_b3", pretrained=False, num_classes=5).state_dict(), eff_path)
    unet_path = tmp_path / "unet.pth"
    torch.save(PretrainedEncoderUNet("resnet34", num_classes=4).state_dict(), unet_path)

    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        efficientnet_weights_path=eff_path,
        unet_weights_path=unet_path,
        model_device="cpu",
    )
    loader = ModelLoader()
    loader.load_all(test_settings)
    eff_model_id = id(loader.efficientnet.model)
    unet_model_id = id(loader.unet.model)

    repo = InMemoryScreeningRepository()
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings
    app_instance.dependency_overrides[get_model_loader] = lambda: loader

    payload = _png_bytes()
    # Submit 3 concurrent screenings + health pings
    posts = await asyncio.gather(
        async_client.post("/api/v1/screenings", files={"file": ("r1.png", payload, "image/png")}),
        async_client.post("/api/v1/screenings", files={"file": ("r2.png", payload, "image/png")}),
        async_client.post("/api/v1/screenings", files={"file": ("r3.png", payload, "image/png")}),
        async_client.get("/api/v1/health"),
    )
    assert all(r.status_code == 202 for r in posts[:3])
    assert posts[3].status_code == 200

    # Models were loaded once and never reloaded across requests
    assert id(loader.efficientnet.model) == eff_model_id
    assert id(loader.unet.model) == unet_model_id

    for p in posts[:3]:
        sid = p.json()["screening_id"]
        rec = (await async_client.get(f"/api/v1/screenings/{sid}")).json()
        assert rec["status"] == "completed"
        assert rec["processing_duration_seconds"] is not None
