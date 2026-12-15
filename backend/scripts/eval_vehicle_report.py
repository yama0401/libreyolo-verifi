#!/usr/bin/env python3
"""Run vehicle-oriented detection eval for the verifier report."""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import cv2

from backend.app.inference import run_predict
from backend.app.model_cache import ModelCache

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "backend" / "data" / "eval"
OUT_JSON = EVAL_DIR / "vehicle_eval_results.json"

MODELS = [
    "LibreYOLO9t.pt",
    "LibreYOLO9s.pt",
    "LibreYOLO9m.pt",
    "LibreYOLO9c.pt",
    "LibreRFDETRn.pt",
    "LibreRFDETRs.pt",
    "LibreRFDETRm.pt",
    "LibreRFDETRl.pt",
    "LibreDFINEn.pt",
    "LibreDFINEs.pt",
    "LibreDFINEm.pt",
    "LibreDFINEl.pt",
    "LibreDFINEx.pt",
    "LibreDEIMn.pt",
    "LibreDEIMs.pt",
    "LibreDEIMm.pt",
    "LibreDEIMl.pt",
    "LibreDEIMx.pt",
]

# COCO-style vehicle labels for a "sound lamp on vehicle" product
VEHICLE_STRICT = {"car", "truck", "bus"}
VEHICLE_BROAD = VEHICLE_STRICT | {"motorcycle"}

IMAGES = {
    "cars": EVAL_DIR / "cars.jpg",
    "no_cars": EVAL_DIR / "no_cars.jpg",
}


def load_rgb(path: Path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"failed to read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def summarize(detections: list[dict]) -> dict:
    by_label: dict[str, int] = {}
    for d in detections:
        by_label[d["label"]] = by_label.get(d["label"], 0) + 1
    vehicle_strict = [d for d in detections if d["label"] in VEHICLE_STRICT]
    vehicle_broad = [d for d in detections if d["label"] in VEHICLE_BROAD]
    non_vehicle = [d for d in detections if d["label"] not in VEHICLE_BROAD]
    return {
        "total": len(detections),
        "by_label": by_label,
        "vehicle_strict_count": len(vehicle_strict),
        "vehicle_broad_count": len(vehicle_broad),
        "non_vehicle_count": len(non_vehicle),
        "vehicle_strict": vehicle_strict,
        "vehicle_broad": vehicle_broad,
        "non_vehicle": non_vehicle,
        "max_vehicle_conf": max((d["conf"] for d in vehicle_broad), default=None),
        "max_non_vehicle_conf": max((d["conf"] for d in non_vehicle), default=None),
    }


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    cache = ModelCache()
    images_rgb = {name: load_rgb(path) for name, path in IMAGES.items()}
    results: list[dict] = []

    for model_id in MODELS:
        row: dict = {"model": model_id, "images": {}}
        t_load0 = time.perf_counter()
        try:
            model, load_ms = cache.get_with_timing(model_id)
            row["load_ok"] = True
            row["load_ms"] = load_ms
        except Exception as exc:  # noqa: BLE001
            row["load_ok"] = False
            row["load_ms"] = (time.perf_counter() - t_load0) * 1000
            row["error"] = str(exc)
            row["traceback"] = traceback.format_exc()
            results.append(row)
            print(f"FAIL load {model_id}: {exc}", flush=True)
            continue

        for img_name, rgb in images_rgb.items():
            try:
                dets, infer_ms, _ = run_predict(model, rgb, 0.25, 0.45)
                det_dicts = [
                    {"label": d.label, "conf": float(d.conf), "xyxy": list(d.xyxy)}
                    for d in dets
                ]
                summary = summarize(det_dicts)
                row["images"][img_name] = {
                    "ok": True,
                    "infer_ms": infer_ms,
                    **summary,
                }
                print(
                    f"OK {model_id} {img_name}: "
                    f"veh={summary['vehicle_broad_count']} "
                    f"other={summary['non_vehicle_count']} "
                    f"{infer_ms:.0f}ms",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                row["images"][img_name] = {
                    "ok": False,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                print(f"FAIL infer {model_id} {img_name}: {exc}", flush=True)

        results.append(row)
        # Persist incrementally so a long run is not lost
        OUT_JSON.write_text(
            json.dumps(
                {
                    "conf": 0.25,
                    "iou": 0.45,
                    "imgsz": None,
                    "vehicle_strict": sorted(VEHICLE_STRICT),
                    "vehicle_broad": sorted(VEHICLE_BROAD),
                    "images": {k: str(v) for k, v in IMAGES.items()},
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
