from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_smoke_continues_after_one_failure(monkeypatch_libreyolo):
    client = TestClient(app)
    r = client.post("/api/smoke", json={"models": ["LibreYOLO9t.pt", "MISSING.pt"]})
    assert r.status_code == 200
    by = {x["model"]: x for x in r.json()["results"]}
    assert by["LibreYOLO9t.pt"]["infer_ok"] is True
    assert by["MISSING.pt"]["load_ok"] is False