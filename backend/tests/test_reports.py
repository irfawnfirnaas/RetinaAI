from datetime import datetime, timezone

import numpy as np
from PIL import Image
import pytest

from app.api.dependencies import get_screening_repository, get_settings_dep
from tests.helpers import InMemoryScreeningRepository, make_test_settings


@pytest.mark.asyncio
async def test_report_json_and_pdf_generation(app_instance, async_client, tmp_path):
    repo = InMemoryScreeningRepository()
    test_settings = make_test_settings(tmp_path)
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings

    # Prepare sample stored images inside temp storage
    uploads_dir = test_settings.resolved_storage_dir / "uploads"
    viz_dir = test_settings.resolved_storage_dir / "visualizations" / "SCR-20261215-RPT1"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(12)
    Image.fromarray(
        rng.integers(20, 220, size=(256, 256, 3), dtype=np.uint8), mode="RGB"
    ).save(uploads_dir / "orig.png")
    Image.fromarray(
        rng.integers(20, 220, size=(256, 256, 3), dtype=np.uint8), mode="RGB"
    ).save(viz_dir / "gradcam_overlay.png")

    now = datetime.now(timezone.utc)
    await repo.create(
        {
            "screening_id": "SCR-20261215-RPT1",
            "uploaded_image_path": "uploads/orig.png",
            "image_metadata": {"original_filename": "eye.png", "width": 256, "height": 256},
            "image_quality": "acceptable",
            "image_quality_notes": "Good exposure.",
            "processing_status": "completed",
            "severity_grade": 2,
            "severity_label": "Moderate DR",
            "dr_present": True,
            "class_probabilities": {"0": 0.05, "1": 0.1, "2": 0.75, "3": 0.08, "4": 0.02},
            "confidence": 0.75,
            "uncertainty": 0.3,
            "lesion_results": {
                "model_version": "unet-v1",
                "classes": {
                    "microaneurysms": {
                        "lesion_class": "microaneurysms",
                        "available": True,
                        "detected": True,
                        "coverage_percent": 0.35,
                    },
                    "hemorrhages": {"lesion_class": "hemorrhages", "available": False},
                    "hard_exudates": {"lesion_class": "hard_exudates", "available": False},
                    "soft_exudates": {"lesion_class": "soft_exudates", "available": False},
                },
            },
            "visualization_paths": {
                "microaneurysms_mask_path": "visualizations/SCR-20261215-RPT1/gradcam_overlay.png",
                "gradcam_overlay_path": "visualizations/SCR-20261215-RPT1/gradcam_overlay.png",
            },
            "gradcam_path": "visualizations/SCR-20261215-RPT1/gradcam_overlay.png",
            "gradcam_metadata": {"available": True, "target_layer": "conv_head"},
            "model_version": "efficientnet-b3-v1.0.0",
            "created_at": now,
            "updated_at": now,
        }
    )

    # 1. JSON Report payload (for Frontend ReportPage)
    json_resp = await async_client.get("/api/v1/screenings/SCR-20261215-RPT1/report")
    assert json_resp.status_code == 200
    payload = json_resp.json()
    assert payload["report_id"] == "RPT-SCR-20261215-RPT1"
    assert payload["screening_id"] == "SCR-20261215-RPT1"
    assert payload["download_pdf_url"] == "/api/v1/screenings/SCR-20261215-RPT1/report/pdf"
    assert "research" in payload["disclaimer"].lower()
    assert payload["classification"]["predicted_grade"] == 2

    # 2. Downloadable PDF via /report/pdf and ?format=pdf
    pdf_resp = await async_client.get(payload["download_pdf_url"])
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert "attachment" in pdf_resp.headers["content-disposition"]
    assert pdf_resp.content.startswith(b"%PDF-")

    pdf_query_resp = await async_client.get(
        "/api/v1/screenings/SCR-20261215-RPT1/report?format=pdf"
    )
    assert pdf_query_resp.status_code == 200
    assert pdf_query_resp.content.startswith(b"%PDF-")


@pytest.mark.asyncio
async def test_report_returns_404_for_unknown_screening(
    app_instance, async_client, tmp_path
):
    repo = InMemoryScreeningRepository()
    test_settings = make_test_settings(tmp_path)
    app_instance.dependency_overrides[get_screening_repository] = lambda: repo
    app_instance.dependency_overrides[get_settings_dep] = lambda: test_settings

    resp = await async_client.get("/api/v1/screenings/SCR-MISSING/report")
    assert resp.status_code == 404
    pdf_resp = await async_client.get("/api/v1/screenings/SCR-MISSING/report/pdf")
    assert pdf_resp.status_code == 404
