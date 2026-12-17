from datetime import datetime, timedelta, timezone

import pytest

from app.api.dependencies import get_screening_repository, get_settings_dep
from tests.helpers import InMemoryScreeningRepository, make_test_settings


@pytest.mark.asyncio
async def test_history_pagination_search_and_filters(
    app_instance, async_client, tmp_path
):
    repo = InMemoryScreeningRepository()
    test_settings = make_test_settings(tmp_path)
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings

    now = datetime.now(timezone.utc)
    await repo.create(
        {
            "screening_id": "SCR-20261215-AAAA",
            "uploaded_image_path": "uploads/a.png",
            "image_metadata": {"original_filename": "eye_alpha.png", "width": 512, "height": 512},
            "image_quality": "acceptable",
            "processing_status": "completed",
            "severity_grade": 2,
            "severity_label": "Moderate DR",
            "dr_present": True,
            "model_version": "efficientnet-b3-v1.0.0",
            "visualization_paths": {},
            "created_at": now - timedelta(days=2),
            "updated_at": now - timedelta(days=2),
        }
    )
    await repo.create(
        {
            "screening_id": "SCR-20261215-BBBB",
            "uploaded_image_path": "uploads/b.png",
            "image_metadata": {"original_filename": "eye_beta.png", "width": 512, "height": 512},
            "image_quality": "acceptable",
            "processing_status": "completed",
            "severity_grade": 0,
            "severity_label": "No DR",
            "dr_present": False,
            "model_version": "efficientnet-b3-v1.0.0",
            "visualization_paths": {},
            "created_at": now - timedelta(days=1),
            "updated_at": now - timedelta(days=1),
        }
    )
    await repo.create(
        {
            "screening_id": "SCR-20261215-CCCC",
            "uploaded_image_path": "uploads/c.png",
            "image_metadata": {"original_filename": "eye_gamma.png", "width": 512, "height": 512},
            "image_quality": "ungradable",
            "processing_status": "failed",
            "severity_grade": None,
            "severity_label": None,
            "dr_present": None,
            "model_version": None,
            "visualization_paths": {},
            "created_at": now,
            "updated_at": now,
        }
    )

    # Pagination
    resp = await async_client.get("/api/v1/screenings?page=1&page_size=2")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 3
    assert data["total_pages"] == 2
    assert len(data["items"]) == 2
    assert data["grade_distribution"]["2"] == 1
    assert data["grade_distribution"]["0"] == 1
    assert data["status_counts"]["completed"] == 2
    assert data["status_counts"]["failed"] == 1

    # Search by screening ID
    search_resp = await async_client.get("/api/v1/screenings?search=AAAA")
    assert search_resp.status_code == 200
    assert search_resp.json()["total"] == 1
    assert search_resp.json()["items"][0]["screening_id"] == "SCR-20261215-AAAA"

    # Filter by severity grade
    grade_resp = await async_client.get("/api/v1/screenings?grade=2")
    assert grade_resp.status_code == 200
    assert grade_resp.json()["total"] == 1
    assert grade_resp.json()["items"][0]["predicted_grade"] == 2

    # Filter by status
    status_resp = await async_client.get("/api/v1/screenings?status=failed")
    assert status_resp.status_code == 200
    assert status_resp.json()["total"] == 1
    assert status_resp.json()["items"][0]["screening_id"] == "SCR-20261215-CCCC"


@pytest.mark.asyncio
async def test_screening_not_found_and_invalid_id_rejected(
    app_instance, async_client, tmp_path
):
    repo = InMemoryScreeningRepository()
    test_settings = make_test_settings(tmp_path)
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings

    missing = await async_client.get("/api/v1/screenings/SCR-DOES-NOT-EXIST")
    assert missing.status_code == 404

    invalid = await async_client.get("/api/v1/screenings/bad!id")
    assert invalid.status_code == 400
