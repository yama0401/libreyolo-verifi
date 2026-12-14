from __future__ import annotations

import cv2
import numpy as np

from backend.app.types import Detection

_JPEG_QUALITY = 85


def annotate_image(
    image_rgb: np.ndarray,
    detections: list[Detection],
    names: object | None = None,  # noqa: ARG001 — reserved for future class-name maps
) -> bytes:
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.xyxy)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{det.label} {det.conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1, th + baseline)
        cv2.rectangle(bgr, (x1, ty - th - baseline), (x1 + tw, ty), (0, 255, 0), -1)
        cv2.putText(
            bgr,
            label,
            (x1, ty - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()