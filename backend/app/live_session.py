from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from pathlib import Path

import cv2
from fastapi import WebSocket

from backend.app.inference import decode_image_bytes, jpeg_to_base64, run_predict
from backend.app.model_cache import ModelCache
from backend.app.types import Detection

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "data" / "uploads"
_UPLOAD_ID_HEX_RE = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)


def new_upload_id() -> str:
    return uuid.uuid4().hex


def _normalized_upload_id(upload_id: str) -> str:
    if _UPLOAD_ID_HEX_RE.fullmatch(upload_id):
        return upload_id.lower()
    try:
        return uuid.UUID(upload_id).hex
    except ValueError as exc:
        raise ValueError(f"Invalid upload_id: {upload_id!r}") from exc


def upload_path(upload_id: str) -> Path:
    if not isinstance(upload_id, str) or not upload_id.strip():
        raise ValueError(f"Invalid upload_id: {upload_id!r}")
    try:
        stem = _normalized_upload_id(upload_id)
    except ValueError:
        raise ValueError(f"Invalid upload_id: {upload_id!r}") from None
    path = (UPLOAD_DIR / f"{stem}.mp4").resolve()
    root = UPLOAD_DIR.resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Invalid upload_id: {upload_id!r}")
    return path


def error_payload(error: str) -> dict:
    return {
        "jpeg_base64": None,
        "inference_ms": None,
        "fps": 0.0,
        "num_detections": 0,
        "detections": [],
        "error": error,
    }


def ensure_upload_dir() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class LiveSessionManager:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.busy = False
        self._stop = asyncio.Event()

    async def start(self) -> bool:
        async with self._lock:
            if self.busy:
                return False
            self.busy = True
            self._stop.clear()
            return True

    async def stop(self) -> None:
        async with self._lock:
            self._stop.set()
            self.busy = False

    def should_stop(self) -> bool:
        return self._stop.is_set()


def _frame_payload(
    detections: list[Detection],
    infer_ms: float,
    jpeg: bytes,
    fps: float,
    error: str | None = None,
) -> dict:
    return {
        "jpeg_base64": jpeg_to_base64(jpeg) if jpeg else None,
        "inference_ms": infer_ms,
        "fps": fps,
        "num_detections": len(detections),
        "detections": [d.model_dump() for d in detections],
        **({"error": error} if error else {}),
    }


async def run_camera_session(
    websocket: WebSocket,
    manager: LiveSessionManager,
    cache: ModelCache,
    model_name: str,
    conf: float,
) -> None:
    model = cache.get(model_name)
    latest_jpeg: bytes | None = None
    last_sent = time.perf_counter()

    while not manager.should_stop():
        try:
            msg = await websocket.receive()
        except Exception:
            break

        if msg.get("type") == "websocket.disconnect":
            break

        if msg.get("text"):
            try:
                data = json.loads(msg["text"])
            except json.JSONDecodeError:
                continue
            if data.get("type") == "stop":
                break
            continue

        if msg.get("bytes"):
            latest_jpeg = msg["bytes"]
            while True:
                try:
                    extra = await asyncio.wait_for(websocket.receive(), timeout=0.001)
                except TimeoutError:
                    break
                if extra.get("type") == "websocket.disconnect":
                    return
                if extra.get("text"):
                    try:
                        data = json.loads(extra["text"])
                    except json.JSONDecodeError:
                        pass
                    else:
                        if data.get("type") == "stop":
                            return
                if extra.get("bytes"):
                    latest_jpeg = extra["bytes"]

            if latest_jpeg is None:
                continue

            try:
                frame_bytes = latest_jpeg
                latest_jpeg = None

                def _infer() -> tuple[list[Detection], float, bytes]:
                    image_rgb = decode_image_bytes(frame_bytes)
                    return run_predict(model, image_rgb, conf, 0.45)

                detections, infer_ms, jpeg = await asyncio.to_thread(_infer)
                now = time.perf_counter()
                fps = 1.0 / (now - last_sent) if now > last_sent else 0.0
                last_sent = now
                await websocket.send_json(
                    _frame_payload(detections, infer_ms, jpeg, fps)
                )
            except Exception as exc:  # noqa: BLE001
                await websocket.send_json(error_payload(str(exc)))
                await manager.stop()
                return


async def run_video_session(
    websocket: WebSocket,
    manager: LiveSessionManager,
    cache: ModelCache,
    model_name: str,
    conf: float,
    upload_id: str,
) -> None:
    try:
        path = upload_path(upload_id)
    except ValueError as exc:
        await websocket.send_json(error_payload(str(exc)))
        return

    if not path.is_file():
        await websocket.send_json(
            error_payload(f"Upload not found: {upload_id}")
        )
        return

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        await websocket.send_json(error_payload("Could not open video"))
        return

    try:
        model = cache.get(model_name)
        fps_cap = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        delay = 1.0 / fps_cap if fps_cap > 0 else 1.0 / 30.0
        last_sent = time.perf_counter()

        while not manager.should_stop():
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            def _infer(
                rgb: object = frame_rgb,
            ) -> tuple[list[Detection], float, bytes]:
                return run_predict(model, rgb, conf, 0.45)  # type: ignore[arg-type]

            try:
                detections, infer_ms, jpeg = await asyncio.to_thread(_infer)
            except Exception as exc:  # noqa: BLE001
                await websocket.send_json(error_payload(str(exc)))
                await manager.stop()
                return

            now = time.perf_counter()
            fps = 1.0 / (now - last_sent) if now > last_sent else 0.0
            last_sent = now
            await websocket.send_json(
                _frame_payload(detections, infer_ms, jpeg, fps)
            )
            await asyncio.sleep(delay)
    finally:
        cap.release()
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass