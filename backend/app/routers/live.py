from __future__ import annotations

import json

from fastapi import APIRouter, File, UploadFile, WebSocket, WebSocketDisconnect

from backend.app.live_session import (
    LiveSessionManager,
    ensure_upload_dir,
    new_upload_id,
    run_camera_session,
    run_video_session,
    upload_path,
)
from backend.app.model_cache import ModelCache

router = APIRouter(prefix="/api", tags=["live"])


def _manager(websocket: WebSocket) -> LiveSessionManager:
    return websocket.app.state.live_manager


def _cache(websocket: WebSocket) -> ModelCache:
    return websocket.app.state.cache


@router.post("/live/upload")
async def live_upload(video: UploadFile = File(...)) -> dict[str, str]:
    ensure_upload_dir()
    upload_id = new_upload_id()
    content = await video.read()
    upload_path(upload_id).write_bytes(content)
    return {"upload_id": upload_id}


@router.websocket("/live")
async def live_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    manager = _manager(websocket)
    cache = _cache(websocket)

    try:
        while True:
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                break

            if message.get("type") == "websocket.disconnect":
                break

            if not message.get("text"):
                continue

            try:
                data = json.loads(message["text"])
            except json.JSONDecodeError:
                await websocket.send_json({"error": "Invalid JSON message"})
                continue

            if data.get("type") != "start":
                if data.get("type") == "stop":
                    await manager.stop()
                continue

            if not await manager.start():
                await websocket.send_json(
                    {"error": "Live session already active"},
                )
                continue

            model_name = data.get("model")
            conf = float(data.get("conf", 0.25))
            source = data.get("source")

            try:
                if not model_name:
                    raise ValueError("model is required")
                if source == "camera":
                    await run_camera_session(
                        websocket, manager, cache, model_name, conf
                    )
                elif source == "video":
                    upload_id = data.get("upload_id")
                    if not upload_id:
                        raise ValueError("upload_id is required for video source")
                    await run_video_session(
                        websocket,
                        manager,
                        cache,
                        model_name,
                        conf,
                        upload_id,
                    )
                else:
                    raise ValueError(f"Unknown source: {source!r}")
            except Exception as exc:  # noqa: BLE001
                await websocket.send_json(
                    {
                        "jpeg_base64": None,
                        "inference_ms": None,
                        "fps": 0.0,
                        "num_detections": 0,
                        "detections": [],
                        "error": str(exc),
                    }
                )
            finally:
                await manager.stop()
    finally:
        await manager.stop()