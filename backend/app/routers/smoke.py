from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Request
from pydantic import BaseModel

from backend.app.inference import decode_image_bytes, run_predict, sample_image_rgb
from backend.app.model_cache import ModelCache
from backend.app.types import SmokeResult

router = APIRouter(prefix="/api", tags=["smoke"])


def _cache(request: Request) -> ModelCache:
    return request.app.state.cache


class SmokeJsonBody(BaseModel):
    models: list[str]
    conf: float = 0.25
    iou: float = 0.45
    imgsz: int | None = None
    max_det: int | None = None


def _smoke_one_model(
    cache: ModelCache,
    checkpoint: str,
    image_rgb,
    confidence: float,
    iou: float,
    imgsz: int | None,
    max_det: int | None,
) -> SmokeResult:
    load_ok = False
    infer_ok = False
    load_ms: float | None = None
    infer_ms: float | None = None
    num_detections = 0
    error: str | None = None
    try:
        model, load_ms = cache.get_with_timing(checkpoint)
        load_ok = True
        detections, infer_ms, _ = run_predict(
            model,
            image_rgb,
            confidence,
            iou,
            imgsz=imgsz,
            max_det=max_det,
        )
        infer_ok = True
        num_detections = len(detections)
    except Exception as exc:  # noqa: BLE001 — per-model isolation
        cache.evict(checkpoint)
        error = str(exc)
    return SmokeResult(
        model=checkpoint,
        load_ok=load_ok,
        load_ms=load_ms,
        infer_ok=infer_ok,
        infer_ms=infer_ms,
        num_detections=num_detections,
        error=error,
    )


def _optional_int(raw: object) -> int | None:
    if raw is None or raw == "":
        return None
    return int(str(raw))


@router.post("/smoke")
async def smoke(request: Request) -> dict[str, list[SmokeResult]]:
    cache = _cache(request)
    content_type = request.headers.get("content-type", "")

    if content_type.startswith("application/json"):
        payload = SmokeJsonBody.model_validate(await request.json())
        model_ids = payload.models
        confidence = payload.conf
        iou = payload.iou
        imgsz = payload.imgsz
        max_det = payload.max_det
        image_rgb = sample_image_rgb()
    else:
        form = await request.form()
        models_raw = form.get("models")
        if models_raw is None:
            return {"results": []}
        models_text = models_raw if isinstance(models_raw, str) else str(models_raw)
        model_ids = json.loads(models_text)
        conf_raw = form.get("conf")
        confidence = float(conf_raw) if conf_raw is not None else 0.25
        iou_raw = form.get("iou")
        iou = float(iou_raw) if iou_raw is not None else 0.45
        imgsz = _optional_int(form.get("imgsz"))
        max_det = _optional_int(form.get("max_det"))
        upload = form.get("image")
        if upload is not None and hasattr(upload, "read"):
            image_rgb = decode_image_bytes(await upload.read())
        else:
            image_rgb = sample_image_rgb()

    results: list[SmokeResult] = []
    for checkpoint in model_ids:
        result = await asyncio.to_thread(
            _smoke_one_model,
            cache,
            checkpoint,
            image_rgb,
            confidence,
            iou,
            imgsz,
            max_det,
        )
        results.append(result)

    return {"results": results}