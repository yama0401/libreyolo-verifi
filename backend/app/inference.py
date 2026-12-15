from __future__ import annotations

import base64
import time
from typing import Any

import cv2
import numpy as np
from libreyolo import SAMPLE_IMAGE

from backend.app.annotate import annotate_image
from backend.app.types import Detection


def decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def sample_image_rgb() -> np.ndarray:
    if isinstance(SAMPLE_IMAGE, np.ndarray):
        img = SAMPLE_IMAGE
    elif isinstance(SAMPLE_IMAGE, (str, bytes)):
        path = SAMPLE_IMAGE.decode() if isinstance(SAMPLE_IMAGE, bytes) else SAMPLE_IMAGE
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Could not load sample image at {path!r}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        img = np.asarray(SAMPLE_IMAGE)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.ndim == 3 and img.shape[-1] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    raise ValueError("Unsupported sample image format")


def _xyxy_values(box_xyxy: object) -> list[float]:
    raw = box_xyxy
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple)):
        raw = raw[0]
    return [float(v) for v in raw]


def extract_detections(result: object) -> list[Detection]:
    names: dict[int, str] = getattr(result, "names", {}) or {}
    detections: list[Detection] = []
    for box in getattr(result, "boxes", []) or []:
        cls_id = int(getattr(box, "cls", 0))
        if hasattr(cls_id, "item"):
            cls_id = int(cls_id.item())
        conf = float(getattr(box, "conf", 0.0))
        if hasattr(conf, "item"):
            conf = float(conf.item())
        label = names.get(cls_id, str(cls_id))
        xyxy = _xyxy_values(getattr(box, "xyxy", [0, 0, 0, 0]))
        detections.append(Detection(label=label, conf=conf, xyxy=xyxy))
    return detections


def run_predict(
    model: Any,
    image_bgr_or_rgb: np.ndarray,
    conf: float,
    iou: float,
    *,
    imgsz: int | None = None,
    max_det: int | None = None,
) -> tuple[list[Detection], float, bytes]:
    image = image_bgr_or_rgb
    if image.ndim == 3 and image.shape[-1] == 3:
        # Heuristic: OpenCV-decoded uploads are RGB after decode_image_bytes;
        # accept either and ensure annotate gets RGB.
        image_rgb = image
    else:
        raise ValueError("Expected HxWx3 image array")

    kwargs: dict[str, object] = {
        "conf": conf,
        "iou": iou,
        "color_format": "rgb",
    }
    if imgsz is not None:
        kwargs["imgsz"] = imgsz
    if max_det is not None:
        kwargs["max_det"] = max_det

    t0 = time.perf_counter()
    out = model(image_rgb, **kwargs)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    result = out[0] if isinstance(out, list) else out
    detections = extract_detections(result)
    annotated = annotate_image(image_rgb, detections)
    return detections, infer_ms, annotated


def jpeg_to_base64(jpeg_bytes: bytes) -> str:
    return base64.b64encode(jpeg_bytes).decode("ascii")