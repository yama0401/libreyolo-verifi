from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.app.security import install_sec_fetch_guard


def build_app():
    app = FastAPI()
    install_sec_fetch_guard(app)

    @app.post("/api/x")
    def x():
        return {"ok": True}

    return app


def test_allows_missing_sec_fetch_site():
    client = TestClient(build_app())
    assert client.post("/api/x").status_code == 200


def test_allows_same_origin():
    client = TestClient(build_app())
    assert client.post("/api/x", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200


def test_rejects_cross_site():
    client = TestClient(build_app())
    assert client.post("/api/x", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403