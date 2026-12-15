from __future__ import annotations

import json

from fastapi import APIRouter, File, Form, Request, UploadFile

from backend.app.inference import decode_image_bytes, jpeg_to_base64, run_predict
from backend.app.model_cache import ModelCache
from backend.app.types import CompareResult

router = APIRouter(prefix="/api", tags=["compare"])


def _cache(request: Request) -> ModelCache:
    return request.app.state.cache


@router.post("/compare")
def compare(
    request: Request,
    image: UploadFile = File(...),
    models: str = Form(...),
    conf: float = Form(0.25),
    iou: float = Form(0.45),
    imgsz: int | None = Form(None),
    max_det: int | None = Form(None),
) -> dict[str, list[CompareResult]]:
    cache = _cache(request)
    model_ids: list[str] = json.loads(models)
    image_rgb = decode_image_bytes(image.file.read())
    results: list[CompareResult] = []

    for checkpoint in model_ids:
        try:
            model = cache.get(checkpoint)
            detections, infer_ms, jpeg = run_predict(
                model,
                image_rgb,
                conf,
                iou,
                imgsz=imgsz,
                max_det=max_det,
            )
            results.append(
                CompareResult(
                    model=checkpoint,
                    inference_ms=infer_ms,
                    annotated_jpeg_base64=jpeg_to_base64(jpeg),
                    detections=detections,
                    error=None,
                )
            )
        except Exception as exc:  # noqa: BLE001 — per-model isolation
            cache.evict(checkpoint)
            results.append(
                CompareResult(
                    model=checkpoint,
                    inference_ms=None,
                    annotated_jpeg_base64=None,
                    detections=[],
                    error=str(exc),
                )
            )

    return {"results": results}