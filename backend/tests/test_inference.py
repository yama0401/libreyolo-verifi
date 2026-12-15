from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from backend.app.inference import extract_detections, run_predict


def test_run_predict_passes_rgb_color_format():
    seen: dict[str, object] = {}

    class FakeModel:
        def __call__(self, source, **kwargs):
            seen["kwargs"] = kwargs
            del source
            box = SimpleNamespace(cls=0, conf=0.5, xyxy=[[0.0, 0.0, 10.0, 10.0]])
            return SimpleNamespace(boxes=[box], names={0: "obj"})

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    run_predict(FakeModel(), image, 0.25, 0.45, imgsz=640, max_det=100)
    kwargs = seen.get("kwargs", {})
    assert kwargs.get("color_format") == "rgb"
    assert kwargs.get("conf") == 0.25
    assert kwargs.get("iou") == 0.45
    assert kwargs.get("imgsz") == 640
    assert kwargs.get("max_det") == 100


def test_extract_detections_empty_boxes():
    result = SimpleNamespace(boxes=[], names={})
    assert extract_detections(result) == []