from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from app.api.dependencies import get_screening_repository, get_settings_dep
from tests.helpers import InMemoryScreeningRepository, make_test_settings


@pytest.mark.asyncio
async def test_cors_allows_configured_vite_origin(async_client):
    resp = await async_client.options(
        "/api/v1/screenings",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


@pytest.mark.asyncio
async def test_response_contracts_match_frontend_typescript_interfaces(
    app_instance, async_client, tmp_path
):
    repo = InMemoryScreeningRepository()
    test_settings = make_test_settings(tmp_path)
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings

    # Upload an image so a record exists in repo
    buf = BytesIO()
    rng = np.random.default_rng(1)
    Image.fromarray(
        rng.integers(40, 210, size=(300, 300, 3), dtype=np.uint8), mode="RGB"
    ).save(buf, format="PNG")

    create_resp = await async_client.post(
        "/api/v1/screenings",
        files={"file": ("compat_test.png", buf.getvalue(), "image/png")},
    )
    assert create_resp.status_code == 202
    create_data = create_resp.json()
    assert {"screening_id", "status", "message"}.issubset(create_data.keys())

    sid = create_data["screening_id"]

    # ScreeningRecord shape
    detail_resp = await async_client.get(f"/api/v1/screenings/{sid}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    for key in (
        "screening_id",
        "created_at",
        "updated_at",
        "status",
        "image_quality",
        "images",
        "classification",
        "lesion_segmentation",
        "grad_cam",
        "model_version",
    ):
        assert key in detail

    # PaginatedScreeningsResponse shape
    list_resp = await async_client.get("/api/v1/screenings?page=1&page_size=10")
    assert list_resp.status_code == 200
    listing = list_resp.json()
    for key in (
        "items",
        "total",
        "page",
        "page_size",
        "total_pages",
        "grade_distribution",
        "status_counts",
    ):
        assert key in listing
    assert set(listing["grade_distribution"].keys()) == {"0", "1", "2", "3", "4"}
    assert set(listing["status_counts"].keys()) == {
        "queued",
        "processing",
        "completed",
        "failed",
    }

    # ScreeningReport shape
    report_resp = await async_client.get(f"/api/v1/screenings/{sid}/report")
    assert report_resp.status_code == 200
    report = report_resp.json()
    for key in (
        "report_id",
        "screening_id",
        "generated_at",
        "screening_date",
        "image_quality",
        "disclaimer",
        "download_pdf_url",
    ):
        assert key in report
