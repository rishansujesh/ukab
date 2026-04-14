from __future__ import annotations

import os

from fastapi.testclient import TestClient
from pytest import MonkeyPatch

import ukab.app.main as main_module


def test_health_endpoint() -> None:
    client = TestClient(main_module.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_db_health_endpoint_ok_when_database_url_set(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://example")

    def fake_db_select_one() -> int:
        assert os.environ.get("DATABASE_URL")
        return 1

    monkeypatch.setattr(main_module, "db_select_one", fake_db_select_one)
    client = TestClient(main_module.app)

    response = client.get("/db/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "db": "ok"}


def test_db_health_endpoint_degraded_when_database_url_missing(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    client = TestClient(main_module.app)

    response = client.get("/db/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["db"] == "error"
    assert "DATABASE_URL" in body["detail"]
