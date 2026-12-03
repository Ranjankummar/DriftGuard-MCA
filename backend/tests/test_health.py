"""Phase 1 tests: the API starts and the health endpoint reports correctly."""
from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint_returns_ok():
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "DriftGuard"
    assert body["components"] == {"database": "ok", "storage": "ok"}
    assert "scikit-learn" in body["library_versions"]


def test_root_endpoint():
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200


def test_unknown_route_returns_404():
    with TestClient(app) as client:
        response = client.get("/api/does-not-exist")
    assert response.status_code == 404


def test_cors_allows_frontend_origin():
    with TestClient(app) as client:
        response = client.options(
            "/api/health",
            headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
        )
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
