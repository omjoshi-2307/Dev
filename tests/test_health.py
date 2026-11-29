"""Tests for the DEV health endpoint."""

from fastapi.testclient import TestClient

from backend.app import main
from backend.app.config import Settings
from backend.app.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["app"] == "DEV"


def test_health_endpoint_reflects_configured_metadata(monkeypatch) -> None:
    monkeypatch.setattr(
        main,
        "settings",
        Settings(DEV_APP_NAME="DEV Staging", DEV_ENVIRONMENT="testing"),
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app": "DEV Staging",
        "environment": "testing",
    }
