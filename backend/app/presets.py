from backend.app.types import Preset

_PRESET_ROWS: list[dict[str, object]] = [
    {"id": "LibreYOLO9t.pt", "label": "YOLOv9-t", "family": "YOLOv9", "default": True},
    {"id": "LibreYOLO9s.pt", "label": "YOLOv9-s", "family": "YOLOv9", "default": False},
    {"id": "LibreRFDETRn.pt", "label": "RF-DETR-n", "family": "RF-DETR", "default": False},
    {"id": "LibreDFINEn.pt", "label": "D-FINE-n", "family": "D-FINE", "default": False},
    {"id": "LibreDEIMn.pt", "label": "DEIM-n", "family": "DEIM", "default": False},
    {"id": "LibreECs.pt", "label": "EdgeCrafter-s", "family": "EdgeCrafter", "default": False},
    {"id": "LibreRTDETRr18.pt", "label": "RT-DETR-r18", "family": "RT-DETR", "default": False},
    {"id": "LibreYOLONASs.pt", "label": "YOLO-NAS-s", "family": "YOLO-NAS", "default": False},
    {"id": "LibreYOLOXn.pt", "label": "YOLOX-n", "family": "YOLOX", "default": False},
    {"id": "LibreYOLO7b.pt", "label": "YOLOv7-b", "family": "YOLOv7", "default": False},
    {"id": "LibreRTMDett.pt", "label": "RTMDet-t", "family": "RTMDet", "default": False},
    {"id": "LibrePICODETs.pt", "label": "PicoDet-s", "family": "PicoDet", "default": False},
]

PRESETS: list[Preset] = [Preset.model_validate(row) for row in _PRESET_ROWS]