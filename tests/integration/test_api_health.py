from fastapi.testclient import TestClient

from app.api.server import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] in {"ok", "degraded"}
    assert payload["db_backend"] in {"sqlite", "mysql"}


def test_memory_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/memory", params={"user_id": "test_user"})
    assert response.status_code == 200
    assert response.json()["user_id"] == "test_user"
    assert isinstance(response.json()["memories"], list)


def test_approve_unknown_task_returns_404():
    with TestClient(app) as client:
        response = client.post("/api/task/not-exist/approve", json={"approved": True})
    assert response.status_code == 404


def test_approve_route_registered():
    paths = app.openapi()["paths"]
    assert "/api/task/{thread_id}/approve" in paths