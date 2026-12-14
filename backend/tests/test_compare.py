from __future__ import annotations

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_compare_returns_per_model_results(monkeypatch_libreyolo):
    client = TestClient(app)
    r = client.post(
        "/api/compare",
        files={"image": ("t.png", _png_bytes(), "image/png")},
        data={"models": '["LibreYOLO9t.pt"]', "conf": "0.25"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["model"] == "LibreYOLO9t.pt"
    assert body["results"][0]["error"] is None
    assert body["results"][0]["annotated_jpeg_base64"]