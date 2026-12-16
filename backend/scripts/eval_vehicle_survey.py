#!/usr/bin/env python3
"""Vehicle-lamp model survey across the agreed viewpoints."""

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

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "backend" / "data" / "eval" / "v2"
OUT = EVAL / "survey_results.json"
WEIGHTS = ROOT / "weights"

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

VEHICLE = {"car", "truck", "bus", "motorcycle"}
CONF = 0.25
IOU = 0.45
THRESHOLDS = [0.25, 0.40, 0.50, 0.60]


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"failed to read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def predict(model, rgb: np.ndarray) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    out = model(rgb, conf=CONF, iou=IOU, color_format="rgb")
    infer_ms = (time.perf_counter() - t0) * 1000.0
    result = out[0] if isinstance(out, list) else out
    dets = [
        {"label": d.label, "conf": float(d.conf), "xyxy": [float(x) for x in d.xyxy]}
        for d in extract_detections(result)
    ]
    return dets, infer_ms


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def coco_xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = box
    return [x, y, x + w, y + h]


def match_boxes(preds: list[dict], gts: list[dict], thr: float) -> dict:
    preds = [p for p in preds if p["label"] in VEHICLE and p["conf"] >= thr]
    preds = sorted(preds, key=lambda p: p["conf"], reverse=True)
    used = set()
    tp = 0
    class_mismatch = 0
    for pred in preds:
        best_i = -1
        best_iou = 0.0
        for i, gt in enumerate(gts):
            if i in used:
                continue
            score = iou_xyxy(pred["xyxy"], coco_xywh_to_xyxy(gt["bbox"]))
            if score > best_iou:
                best_iou = score
                best_i = i
        if best_i >= 0 and best_iou >= 0.5:
            used.add(best_i)
            tp += 1
            if pred["label"] != gts[best_i]["label"]:
                class_mismatch += 1
    fp = len(preds) - tp
    fn = len(gts) - tp
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "class_mismatch": class_mismatch,
        "pred_count": len(preds),
        "gt_count": len(gts),
    }


def lamp_on(dets: list[dict], thr: float) -> bool:
    return any(d["label"] in VEHICLE and d["conf"] >= thr for d in dets)


def main() -> None:
    coco_manifest = json.loads((EVAL / "coco_manifest.json").read_text())
    scene_manifest = json.loads((EVAL / "scene_manifest.json").read_text())
    video_labels = json.loads((EVAL / "video_labels.json").read_text())

    coco_images = []
    for row in coco_manifest:
        coco_images.append({**row, "rgb": load_rgb(EVAL / "coco" / row["file"])})

    scene_images = []
    for row in scene_manifest:
        scene_images.append({**row, "rgb": load_rgb(EVAL / "scenes" / row["file"])})

    cap = cv2.VideoCapture(str(EVAL / "video" / "car-detection.mp4"))
    video_frames = []
    wanted = {f["index"]: f["vehicle_present"] for f in video_labels["frames"]}
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx in wanted:
            video_frames.append(
                {
                    "index": idx,
                    "vehicle_present": wanted[idx],
                    "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                }
            )
        idx += 1
    cap.release()

    latency_image = coco_images[0]["rgb"]
    cache = ModelCache()
    results = []

    for model_id in MODELS:
        row: dict = {"model": model_id}
        weight_path = WEIGHTS / model_id
        row["weight_mb"] = round(weight_path.stat().st_size / (1024 * 1024), 1) if weight_path.exists() else None
        try:
            model, load_ms = cache.get_with_timing(model_id)
            row["load_ok"] = True
            row["load_ms"] = load_ms
        except Exception as exc:  # noqa: BLE001
            row["load_ok"] = False
            row["error"] = str(exc)
            results.append(row)
            print(f"FAIL load {model_id}: {exc}", flush=True)
            OUT.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
            continue

        # Warmup then median latency on one fixed image.
        for _ in range(2):
            predict(model, latency_image)
        samples = []
        for _ in range(5):
            _, ms = predict(model, latency_image)
            samples.append(ms)
        row["latency_ms"] = {
            "median": statistics.median(samples),
            "mean": statistics.mean(samples),
            "samples": samples,
        }

        coco_rows = []
        for item in coco_images:
            dets, ms = predict(model, item["rgb"])
            coco_rows.append(
                {
                    "file": item["file"],
                    "split": item["split"],
                    "tag": item["tag"],
                    "infer_ms": ms,
                    "gt": item["vehicles"],
                    "detections": dets,
                }
            )
        row["coco"] = coco_rows

        scene_rows = []
        for item in scene_images:
            dets, ms = predict(model, item["rgb"])
            scene_rows.append(
                {
                    "file": item["file"],
                    "condition": item["condition"],
                    "vehicle_present": item["vehicle_present"],
                    "infer_ms": ms,
                    "detections": dets,
                }
            )
        row["scenes"] = scene_rows

        video_rows = []
        for item in video_frames:
            dets, ms = predict(model, item["rgb"])
            video_rows.append(
                {
                    "index": item["index"],
                    "vehicle_present": item["vehicle_present"],
                    "infer_ms": ms,
                    "detections": dets,
                }
            )
        row["video"] = video_rows

        # Compact metrics at each threshold for live progress.
        metrics = {}
        for thr in THRESHOLDS:
            tp = fp = fn = class_mismatch = 0
            pos_hit = pos_total = neg_fire = neg_total = 0
            for item in coco_rows:
                matched = match_boxes(item["detections"], item["gt"], thr)
                tp += matched["tp"]
                fp += matched["fp"]
                fn += matched["fn"]
                class_mismatch += matched["class_mismatch"]
                fired = lamp_on(item["detections"], thr)
                if item["split"] == "coco_pos":
                    pos_total += 1
                    pos_hit += int(fired)
                else:
                    neg_total += 1
                    neg_fire += int(fired)
            scene_pos_hit = scene_pos = scene_neg_fire = scene_neg = 0
            for item in scene_rows:
                fired = lamp_on(item["detections"], thr)
                if item["vehicle_present"]:
                    scene_pos += 1
                    scene_pos_hit += int(fired)
                else:
                    scene_neg += 1
                    scene_neg_fire += int(fired)
            vid_tp = vid_fn = vid_fp = vid_tn = 0
            prev = None
            flickers = 0
            for item in video_rows:
                fired = lamp_on(item["detections"], thr)
                if prev is not None and fired != prev:
                    flickers += 1
                prev = fired
                if item["vehicle_present"] and fired:
                    vid_tp += 1
                elif item["vehicle_present"] and not fired:
                    vid_fn += 1
                elif (not item["vehicle_present"]) and fired:
                    vid_fp += 1
                else:
                    vid_tn += 1
            precision = tp / (tp + fp) if (tp + fp) else None
            recall = tp / (tp + fn) if (tp + fn) else None
            metrics[str(thr)] = {
                "box_precision": precision,
                "box_recall": recall,
                "box_tp": tp,
                "box_fp": fp,
                "box_fn": fn,
                "class_mismatch": class_mismatch,
                "coco_pos_recall": pos_hit / pos_total if pos_total else None,
                "coco_neg_fp_rate": neg_fire / neg_total if neg_total else None,
                "coco_pos_hit": pos_hit,
                "coco_pos_total": pos_total,
                "coco_neg_fire": neg_fire,
                "coco_neg_total": neg_total,
                "scene_pos_hit": scene_pos_hit,
                "scene_pos_total": scene_pos,
                "scene_neg_fire": scene_neg_fire,
                "scene_neg_total": scene_neg,
                "video_tp": vid_tp,
                "video_fn": vid_fn,
                "video_fp": vid_fp,
                "video_tn": vid_tn,
                "video_state_changes": flickers,
            }
        row["metrics"] = metrics
        results.append(row)
        m = metrics["0.25"]
        print(
            f"OK {model_id} med={row['latency_ms']['median']:.0f}ms "
            f"recall={m['box_recall']:.3f} prec={m['box_precision']} "
            f"coco_fp={m['coco_neg_fire']}/{m['coco_neg_total']} "
            f"scene_fp={m['scene_neg_fire']}/{m['scene_neg_total']} "
            f"video_fn={m['video_fn']} video_fp={m['video_fp']}",
            flush=True,
        )
        OUT.write_text(
            json.dumps(
                {
                    "conf": CONF,
                    "iou": IOU,
                    "thresholds": THRESHOLDS,
                    "vehicle_classes": sorted(VEHICLE),
                    "device": "cpu",
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        cache.evict(model_id)
        del model
        gc.collect()

    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
