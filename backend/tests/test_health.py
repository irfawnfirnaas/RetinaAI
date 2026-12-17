import pytest

from app.database.mongodb import mongo_manager


@pytest.mark.asyncio
async def test_health_endpoint_reports_connected_db_and_missing_models(
    async_client, monkeypatch
):
    async def mock_ping():
        return True, None

    monkeypatch.setattr(mongo_manager, "ping", mock_ping)

    response = await async_client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "ok"
    assert data["service"] == "RetinaAI FastAPI"
    assert data["version"] == "1.0.0"
    assert data["database"]["status"] == "connected"
    assert data["models"]["efficientnet"]["available"] is False
    assert data["models"]["unet"]["available"] is False
    assert data["models"]["gradcam"]["available"] is False


@pytest.mark.asyncio
async def test_health_endpoint_reports_degraded_when_mongodb_unavailable(
    async_client, monkeypatch
):
    async def mock_ping():
        return False, "MongoDB connection failed."

    monkeypatch.setattr(mongo_manager, "ping", mock_ping)

    response = await async_client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "degraded"
    assert data["database"]["status"] == "disconnected"
    assert data["database"]["message"] == "MongoDB connection failed."


@pytest.mark.asyncio
async def test_unknown_route_returns_normalized_error_shape(async_client):
    response = await async_client.get("/api/v1/does-not-exist")
    assert response.status_code == 404
    data = response.json()
    assert set(["status", "code", "message", "detail"]).issubset(data.keys())
