#!/usr/bin/env python3
"""Measure lamp decisions when imgsz or iou changes. conf stays 0.25."""

from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from backend.app.inference import extract_detections
from backend.app.model_cache import ModelCache
from backend.scripts.eval_vehicle_survey import MODELS, VEHICLE

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "backend" / "data" / "eval" / "v2"
OUT = EVAL / "operating_point.json"

SETTINGS = [
    {"name": "default", "imgsz": None, "iou": 0.45},
    {"name": "imgsz640", "imgsz": 640, "iou": 0.45},
    {"name": "imgsz1280", "imgsz": 1280, "iou": 0.45},
    {"name": "iou070", "imgsz": None, "iou": 0.70},
]


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"failed to read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def predict(model, rgb: np.ndarray, imgsz: int | None, iou: float) -> tuple[list[dict], float]:
    kwargs: dict = {"conf": 0.25, "iou": iou, "color_format": "rgb"}
    if imgsz is not None:
        kwargs["imgsz"] = imgsz
    t0 = time.perf_counter()
    out = model(rgb, **kwargs)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    result = out[0] if isinstance(out, list) else out
    dets = [
        {"label": d.label, "conf": float(d.conf), "xyxy": [float(x) for x in d.xyxy]}
        for d in extract_detections(result)
    ]
    return dets, infer_ms


def lamp_on(dets: list[dict]) -> bool:
    return any(d["label"] in VEHICLE and d["conf"] >= 0.25 for d in dets)


def main() -> None:
    scenes = json.loads((EVAL / "scene_manifest.json").read_text())
    images = [{**row, "rgb": load_rgb(EVAL / "scenes" / row["file"])} for row in scenes]
    cache = ModelCache()
    results = []
    for model_id in MODELS:
        model, _ = cache.get_with_timing(model_id)
        row: dict = {"model": model_id, "settings": {}}
        for setting in SETTINGS:
            # one warmup, then one timed pass used for lamp decisions
            predict(model, images[0]["rgb"], setting["imgsz"], setting["iou"])
            samples = []
            scene_rows = []
            for item in images:
                dets, ms = predict(model, item["rgb"], setting["imgsz"], setting["iou"])
                samples.append(ms)
                hits = [
                    {"label": d["label"], "conf": round(d["conf"], 3)}
                    for d in dets
                    if d["label"] in VEHICLE and d["conf"] >= 0.25
                ]
                scene_rows.append(
                    {
                        "file": item["file"],
                        "vehicle_present": item["vehicle_present"],
                        "lamp": lamp_on(dets),
                        "hits": hits,
                        "infer_ms": round(ms, 1),
                    }
                )
            pos = [s for s in scene_rows if s["vehicle_present"]]
            neg = [s for s in scene_rows if not s["vehicle_present"]]
            row["settings"][setting["name"]] = {
                "imgsz": setting["imgsz"],
                "iou": setting["iou"],
                "latency_median_ms": round(statistics.median(samples), 1),
                "scene_hit": sum(1 for s in pos if s["lamp"]),
                "scene_pos": len(pos),
                "scene_fp": sum(1 for s in neg if s["lamp"]),
                "scene_neg": len(neg),
                "misses": [s["file"] for s in pos if not s["lamp"]],
                "false": [s["file"] for s in neg if s["lamp"]],
                "scenes": scene_rows,
            }
            print(
                f"{model_id} {setting['name']} hit={row['settings'][setting['name']]['scene_hit']}/"
                f"{len(pos)} fp={row['settings'][setting['name']]['scene_fp']} "
                f"med={row['settings'][setting['name']]['latency_median_ms']}ms "
                f"miss={row['settings'][setting['name']]['misses']}",
                flush=True,
            )
        results.append(row)
        OUT.write_text(json.dumps({"conf": 0.25, "results": results}, indent=2), encoding="utf-8")
        cache.evict(model_id)
        del model
        gc.collect()
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
