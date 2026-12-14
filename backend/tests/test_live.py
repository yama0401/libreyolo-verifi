from __future__ import annotations

import io
import json

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app


def _tiny_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(120, 80, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def test_live_upload_returns_id(tmp_path, monkeypatch):
    client = TestClient(app)
    r = client.post(
        "/api/live/upload",
        files={"video": ("a.mp4", b"not-a-real-mp4", "video/mp4")},
    )
    assert r.status_code == 200
    assert "upload_id" in r.json()


def test_rejected_second_client_disconnect_keeps_first_session_busy(
    monkeypatch_libreyolo,
):
    client = TestClient(app)
    start = {
        "type": "start",
        "model": "LibreYOLO9t.pt",
        "conf": 0.25,
        "source": "camera",
    }
    with client.websocket_connect("/api/live") as ws1:
        ws1.send_json(start)
        ws1.send_bytes(_tiny_jpeg())
        first = ws1.receive_json()
        assert first.get("jpeg_base64")

        with client.websocket_connect("/api/live") as ws2:
            ws2.send_json(start)
            rejected = ws2.receive_json()
            assert rejected.get("error")

        with client.websocket_connect("/api/live") as ws3:
            ws3.send_json(start)
            still_busy = ws3.receive_json()
            assert still_busy.get("error")

        ws1.send_bytes(_tiny_jpeg())
        second = ws1.receive_json()
        assert second.get("jpeg_base64")
        ws1.send_json({"type": "stop"})


def test_second_live_start_rejected(monkeypatch_libreyolo):
    client = TestClient(app)
    with client.websocket_connect("/api/live") as ws1:
        ws1.send_json(
            {
                "type": "start",
                "model": "LibreYOLO9t.pt",
                "conf": 0.25,
                "source": "camera",
            }
        )
        ws1.send_bytes(_tiny_jpeg())
        with client.websocket_connect("/api/live") as ws2:
            ws2.send_json(
                {
                    "type": "start",
                    "model": "LibreYOLO9t.pt",
                    "conf": 0.25,
                    "source": "camera",
                }
            )
            msg = ws2.receive_json()
            assert msg.get("error")


def test_camera_frame_returns_detection_payload(monkeypatch_libreyolo):
    client = TestClient(app)
    with client.websocket_connect("/api/live") as ws:
        ws.send_json(
            {
                "type": "start",
                "model": "LibreYOLO9t.pt",
                "conf": 0.25,
                "source": "camera",
            }
        )
        ws.send_bytes(_tiny_jpeg())
        msg = ws.receive_json()
        assert msg.get("jpeg_base64")
        assert msg.get("inference_ms") is not None
        assert msg.get("num_detections") == 1
        assert len(msg.get("detections", [])) == 1
        ws.send_json({"type": "stop"})


class _FakeVideoCapture:
    def __init__(self, path: str) -> None:
        del path
        self._frames = [
            np.zeros((8, 8, 3), dtype=np.uint8),
            np.zeros((8, 8, 3), dtype=np.uint8),
        ]
        self._idx = 0

    def isOpened(self) -> bool:
        return True

    def read(self):
        if self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return 1000.0
        return 0.0

    def release(self) -> None:
        pass


def test_video_rejects_path_traversal_upload_id(monkeypatch_libreyolo):
    client = TestClient(app)
    with client.websocket_connect("/api/live") as ws:
        ws.send_json(
            {
                "type": "start",
                "model": "LibreYOLO9t.pt",
                "conf": 0.25,
                "source": "video",
                "upload_id": "../etc/passwd",
            }
        )
        msg = ws.receive_json()
        assert "Invalid upload_id" in msg.get("error", "")
        assert msg.get("num_detections") == 0
        assert msg.get("detections") == []


def test_video_source_runs_frames(monkeypatch_libreyolo, monkeypatch):
    monkeypatch.setattr(
        "backend.app.live_session.cv2.VideoCapture", _FakeVideoCapture
    )
    client = TestClient(app)
    up = client.post(
        "/api/live/upload",
        files={"video": ("a.mp4", b"fake", "video/mp4")},
    )
    upload_id = up.json()["upload_id"]
    with client.websocket_connect("/api/live") as ws:
        ws.send_json(
            {
                "type": "start",
                "model": "LibreYOLO9t.pt",
                "conf": 0.25,
                "source": "video",
                "upload_id": upload_id,
            }
        )
        frames = []
        while True:
            msg = ws.receive_json()
            if msg.get("error") and not msg.get("jpeg_base64"):
                break
            if msg.get("jpeg_base64"):
                frames.append(msg)
            if len(frames) >= 2:
                break
        assert len(frames) == 2
        assert frames[0]["num_detections"] == 1