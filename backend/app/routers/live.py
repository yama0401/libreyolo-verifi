from __future__ import annotations

import json

from fastapi import APIRouter, File, UploadFile, WebSocket
from starlette.websockets import WebSocketDisconnect, WebSocketDisconnected

from backend.app.live_session import (
    LiveSessionManager,
    ensure_upload_dir,
    error_payload,
    new_upload_id,
    run_camera_session,
    run_video_session,
    upload_path,
)
from backend.app.model_cache import ModelCache

router = APIRouter(prefix="/api", tags=["live"])

_WEBSOCKET_GONE = (WebSocketDisconnect, WebSocketDisconnected)


def _manager(websocket: WebSocket) -> LiveSessionManager:
    return websocket.app.state.live_manager


def _cache(websocket: WebSocket) -> ModelCache:
    return websocket.app.state.cache


async def _send_json(websocket: WebSocket, payload: dict) -> bool:
    """Send JSON; return False if the socket is already closed."""
    try:
        await websocket.send_json(payload)
    except _WEBSOCKET_GONE:
        return False
    return True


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
            except _WEBSOCKET_GONE:
                break

            if message.get("type") == "websocket.disconnect":
                break

            if not message.get("text"):
                continue

            try:
                data = json.loads(message["text"])
            except json.JSONDecodeError:
                if not await _send_json(websocket, {"error": "Invalid JSON message"}):
                    break
                continue

            if data.get("type") != "start":
                if data.get("type") == "stop":
                    await manager.stop(websocket)
                continue

            if not await manager.start(websocket):
                if not await _send_json(
                    websocket,
                    {"error": "Live session already active"},
                ):
                    break
                continue

            model_name = data.get("model")
            conf = float(data.get("conf", 0.25))
            iou = float(data.get("iou", 0.45))
            imgsz_raw = data.get("imgsz")
            imgsz = int(imgsz_raw) if imgsz_raw not in (None, "") else None
            max_det_raw = data.get("max_det")
            max_det = int(max_det_raw) if max_det_raw not in (None, "") else None
            source = data.get("source")

            try:
                if not model_name:
                    raise ValueError("model is required")
                if source == "camera":
                    await run_camera_session(
                        websocket,
                        manager,
                        cache,
                        model_name,
                        conf,
                        iou=iou,
                        imgsz=imgsz,
                        max_det=max_det,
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
                        iou=iou,
                        imgsz=imgsz,
                        max_det=max_det,
                    )
                else:
                    raise ValueError(f"Unknown source: {source!r}")
            except _WEBSOCKET_GONE:
                break
            except Exception as exc:  # noqa: BLE001
                if not await _send_json(websocket, error_payload(str(exc))):
                    break
            finally:
                await manager.stop(websocket)
    finally:
        await manager.stop(websocket)