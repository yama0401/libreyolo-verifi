import numpy as np
from backend.app.annotate import annotate_image
from backend.app.types import Detection


def test_annotate_returns_jpeg_bytes():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    dets = [Detection(label="person", conf=0.9, xyxy=[10, 10, 40, 40])]
    out = annotate_image(img, dets)
    assert out[:2] == b"\xff\xd8"