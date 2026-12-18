#!/usr/bin/env python3
"""Vehicle-only COCO mAP on a 500-image val2017 subset.

Matches the LibreYOLO docs style (val2017 sample, mAP50 / mAP50-95) but
restricts evaluation to car / motorcycle / bus / truck.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from libreyolo import LibreYOLO
from libreyolo.data.utils import DATASETS_DIR, download

VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
DEFAULT_MODELS = [
    "LibreDFINEm.pt",
    "LibreDEIMx.pt",
    "LibreRFDETRn.pt",
    "LibreYOLO9m.pt",
    "LibreDFINEl.pt",
]

COCO2017_HF_URL = "https://huggingface.co/datasets/LibreYOLO/coco2017/resolve/main"
ROOT = Path(__file__).resolve().parents[2]
OUT_DEFAULT = ROOT / "backend" / "data" / "eval" / "v2" / "vehicle_coco_map.json"


def ensure_coco_val(full_dir: Path) -> Path:
    """Download COCO val2017 + LibreYOLO labels if missing."""
    images = full_dir / "images" / "val2017"
    labels = full_dir / "labels" / "val2017"
    ann = full_dir / "annotations" / "instances_val2017.json"
    if images.is_dir() and any(images.glob("*.jpg")) and labels.is_dir() and ann.is_file():
        return full_dir

    full_dir.mkdir(parents=True, exist_ok=True)
    print(f"Preparing full COCO val under {full_dir}", flush=True)
    download([COCO2017_HF_URL + "/instances_val2017.json"], dir=full_dir / "annotations")
    download([COCO2017_HF_URL + "/coco2017labels-libreyolo.zip"], dir=full_dir.parent)

    # labels zip extracts to coco/labels next to sibling folders; normalize if needed
    sibling_labels = full_dir.parent / "coco" / "labels"
    if sibling_labels.is_dir() and not labels.exists():
        labels.parent.mkdir(parents=True, exist_ok=True)
        if not (full_dir / "labels").exists():
            shutil.move(str(sibling_labels), str(full_dir / "labels"))

    img_zip_dir = full_dir / "images"
    img_zip_dir.mkdir(parents=True, exist_ok=True)
    if not images.is_dir() or not any(images.glob("*.jpg")):
        download(
            ["http://images.cocodataset.org/zips/val2017.zip"],
            dir=img_zip_dir,
            threads=1,
        )
        # download() may leave a zip; extract if needed
        zpath = img_zip_dir / "val2017.zip"
        if zpath.is_file() and not images.is_dir():
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(img_zip_dir)
    return full_dir


def build_subset(full_dir: Path, subset_dir: Path, n: int = 500) -> Path:
    """Build a deterministic first-N filename subset with images, labels, list."""
    images_src = full_dir / "images" / "val2017"
    labels_src = full_dir / "labels" / "val2017"
    jpgs = sorted(images_src.glob("*.jpg"))
    if len(jpgs) < n:
        raise RuntimeError(f"need {n} images, found {len(jpgs)} in {images_src}")

    chosen = jpgs[:n]
    img_dst = subset_dir / "images" / "val2017"
    lab_dst = subset_dir / "labels" / "val2017"
    img_dst.mkdir(parents=True, exist_ok=True)
    lab_dst.mkdir(parents=True, exist_ok=True)

    lines = []
    for src in chosen:
        dst = img_dst / src.name
        if not dst.exists():
            dst.symlink_to(src.resolve())
        lab = labels_src / f"{src.stem}.txt"
        lab_out = lab_dst / lab.name
        if lab.is_file() and not lab_out.exists():
            lab_out.symlink_to(lab.resolve())
        elif not lab.is_file() and not lab_out.exists():
            lab_out.write_text("", encoding="utf-8")
        lines.append(f"./images/val2017/{src.name}")

    list_path = subset_dir / "val2017.txt"
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # copy names from coco-val-only style yaml beside the subset
    yaml_path = subset_dir / "coco500-val.yaml"
    yaml_path.write_text(
        f"""# Deterministic first-{n} images of COCO val2017 (sorted by filename)
path: {subset_dir}
train: val2017.txt
val: val2017.txt
test:
nc: 80
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: airplane
  5: bus
  6: train
  7: truck
  8: boat
  9: traffic light
  10: fire hydrant
  11: stop sign
  12: parking meter
  13: bench
  14: bird
  15: cat
  16: dog
  17: horse
  18: sheep
  19: cow
  20: elephant
  21: bear
  22: zebra
  23: giraffe
  24: backpack
  25: umbrella
  26: handbag
  27: tie
  28: suitcase
  29: frisbee
  30: skis
  31: snowboard
  32: sports ball
  33: kite
  34: baseball bat
  35: baseball glove
  36: skateboard
  37: surfboard
  38: tennis racket
  39: bottle
  40: wine glass
  41: cup
  42: fork
  43: knife
  44: spoon
  45: bowl
  46: banana
  47: apple
  48: sandwich
  49: orange
  50: broccoli
  51: carrot
  52: hot dog
  53: pizza
  54: donut
  55: cake
  56: chair
  57: couch
  58: potted plant
  59: bed
  60: dining table
  61: toilet
  62: tv
  63: laptop
  64: mouse
  65: remote
  66: keyboard
  67: cell phone
  68: microwave
  69: oven
  70: toaster
  71: sink
  72: refrigerator
  73: book
  74: clock
  75: vase
  76: scissors
  77: teddy bear
  78: hair drier
  79: toothbrush
""",
        encoding="utf-8",
    )
    print(f"Subset ready: {n} images at {subset_dir}", flush=True)
    return yaml_path


def pick_metric(metrics: dict, *keys: str):
    for k in keys:
        if k in metrics:
            return metrics[k]
    # fuzzy
    for k, v in metrics.items():
        for want in keys:
            if want in k:
                return v
    return None


def run_one(model_id: str, data_yaml: Path, imgsz: int, batch: int, device: str) -> dict:
    print(f"\n=== {model_id} ===", flush=True)
    model = LibreYOLO(model_id)
    metrics = model.val(
        data=str(data_yaml),
        classes=VEHICLE_CLASSES,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=2,
        verbose=True,
        allow_download_scripts=False,
    )
    row = {
        "model": model_id,
        "mAP50": pick_metric(metrics, "metrics/mAP50", "mAP50"),
        "mAP50-95": pick_metric(metrics, "metrics/mAP50-95", "mAP50-95"),
        "precision": pick_metric(metrics, "metrics/precision", "precision"),
        "recall": pick_metric(metrics, "metrics/recall", "recall"),
        "metrics": {k: float(v) if isinstance(v, (int, float)) else v for k, v in metrics.items()
                    if isinstance(v, (int, float)) or (hasattr(v, "item") is False and isinstance(v, str))},
    }
    # keep only scalar-ish metrics for JSON
    clean = {}
    for k, v in metrics.items():
        try:
            clean[k] = float(v)
        except (TypeError, ValueError):
            continue
    row["metrics"] = clean
    print(
        f"{model_id}: mAP50={row['mAP50']} mAP50-95={row['mAP50-95']} "
        f"P={row['precision']} R={row['recall']}",
        flush=True,
    )
    del model
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()

    full_dir = Path(DATASETS_DIR) / "coco"
    subset_dir = Path(DATASETS_DIR) / f"coco{args.n}-val"
    ensure_coco_val(full_dir)
    data_yaml = build_subset(full_dir, subset_dir, n=args.n)

    results = []
    for mid in args.models:
        try:
            results.append(run_one(mid, data_yaml, args.imgsz, args.batch, args.device))
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {mid}: {exc}", flush=True)
            results.append({"model": mid, "error": str(exc)})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vehicle_classes": VEHICLE_CLASSES,
            "class_names": ["car", "motorcycle", "bus", "truck"],
            "n_images": args.n,
            "imgsz": args.imgsz,
            "device": args.device,
            "data": str(data_yaml),
            "note": "Deterministic first-N val2017 filenames; vehicle-class-filtered mAP",
            "results": results,
        }
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
