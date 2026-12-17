from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app.api.dependencies import get_screening_repository, get_settings_dep
from tests.helpers import InMemoryScreeningRepository, make_test_settings


def _make_image_bytes(width: int = 512, height: int = 512, fmt: str = "PNG") -> bytes:
    rng = np.random.default_rng(42)
    arr = rng.integers(35, 200, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_valid_fundus_upload_creates_screening_and_stores_assets(
    app_instance, async_client, tmp_path
):
    repo = InMemoryScreeningRepository()
    test_settings = make_test_settings(tmp_path)
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings

    img_bytes = _make_image_bytes(512, 512, "PNG")
    response = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("fundus_01.png", img_bytes, "image/png")},
    )

    assert response.status_code == 202
    payload = response.json()
    assert payload["screening_id"].startswith("SCR-")
    assert payload["status"] == "queued"

    # Background task ran in ASGI transport; without trained weights, it transitions cleanly to failed
    record_resp = await async_client.get(f"/api/v1/screenings/{payload['screening_id']}")
    assert record_resp.status_code == 200
    record = record_resp.json()
    assert record["screening_id"] == payload["screening_id"]
    assert record["image_quality"] == "acceptable"
    assert record["images"]["width"] == 512
    assert record["images"]["height"] == 512
    assert record["status"] == "failed"
    assert "weights are not loaded" in record["error_message"].lower()

    # Original and thumbnail assets should be retrievable safely
    orig_resp = await async_client.get(record["images"]["original_url"])
    assert orig_resp.status_code == 200
    assert orig_resp.headers["content-type"] == "image/png"


@pytest.mark.asyncio
async def test_rejects_unsupported_file_type_and_corrupted_images(
    app_instance, async_client, tmp_path
):
    repo = InMemoryScreeningRepository()
    test_settings = make_test_settings(tmp_path)
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings

    # Unsupported PDF
    pdf_resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("report.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert pdf_resp.status_code == 415

    # Empty file
    empty_resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_resp.status_code == 400

    # Corrupted bytes claiming to be PNG
    bad_resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("corrupt.png", b"not-a-valid-png", "image/png")},
    )
    assert bad_resp.status_code == 400

    # Oversized file (>1 MB in test_settings)
    oversized = b"\x89PNG\r\n\x1a\n" + b"0" * (1024 * 1024 + 50)
    big_resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("huge.png", oversized, "image/png")},
    )
    assert big_resp.status_code == 413


@pytest.mark.asyncio
async def test_low_resolution_image_marked_ungradable(
    app_instance, async_client, tmp_path
):
    repo = InMemoryScreeningRepository()
    test_settings = make_test_settings(tmp_path)
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings

    tiny_bytes = _make_image_bytes(100, 100, "JPEG")
    resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("tiny.jpg", tiny_bytes, "image/jpeg")},
    )
    assert resp.status_code == 202
    sid = resp.json()["screening_id"]

    rec = (await async_client.get(f"/api/v1/screenings/{sid}")).json()
    assert rec["image_quality"] == "ungradable"
    assert rec["status"] == "failed"
    assert "below minimum" in rec["error_message"]
