from backend.app.types import Preset

_PRESET_ROWS: list[dict[str, object]] = [
    # YOLOv9
    {"id": "LibreYOLO9t.pt", "label": "YOLOv9-t", "family": "YOLOv9", "default": True},
    {"id": "LibreYOLO9s.pt", "label": "YOLOv9-s", "family": "YOLOv9", "default": False},
    {"id": "LibreYOLO9m.pt", "label": "YOLOv9-m", "family": "YOLOv9", "default": False},
    {"id": "LibreYOLO9c.pt", "label": "YOLOv9-c", "family": "YOLOv9", "default": False},
    # RF-DETR (needs libreyolo[rfdetr] for some installs)
    {"id": "LibreRFDETRn.pt", "label": "RF-DETR-n", "family": "RF-DETR", "default": False},
    {"id": "LibreRFDETRs.pt", "label": "RF-DETR-s", "family": "RF-DETR", "default": False},
    {"id": "LibreRFDETRm.pt", "label": "RF-DETR-m", "family": "RF-DETR", "default": False},
    {"id": "LibreRFDETRl.pt", "label": "RF-DETR-l", "family": "RF-DETR", "default": False},
    # D-FINE
    {"id": "LibreDFINEn.pt", "label": "D-FINE-n", "family": "D-FINE", "default": False},
    {"id": "LibreDFINEs.pt", "label": "D-FINE-s", "family": "D-FINE", "default": False},
    {"id": "LibreDFINEm.pt", "label": "D-FINE-m", "family": "D-FINE", "default": False},
    {"id": "LibreDFINEl.pt", "label": "D-FINE-l", "family": "D-FINE", "default": False},
    {"id": "LibreDFINEx.pt", "label": "D-FINE-x", "family": "D-FINE", "default": False},
    # DEIM
    {"id": "LibreDEIMn.pt", "label": "DEIM-n", "family": "DEIM", "default": False},
    {"id": "LibreDEIMs.pt", "label": "DEIM-s", "family": "DEIM", "default": False},
    {"id": "LibreDEIMm.pt", "label": "DEIM-m", "family": "DEIM", "default": False},
    {"id": "LibreDEIMl.pt", "label": "DEIM-l", "family": "DEIM", "default": False},
    {"id": "LibreDEIMx.pt", "label": "DEIM-x", "family": "DEIM", "default": False},
    # Other core detectors
    {"id": "LibreECs.pt", "label": "EdgeCrafter-s", "family": "EdgeCrafter", "default": False},
    {"id": "LibreRTDETRr18.pt", "label": "RT-DETR-r18", "family": "RT-DETR", "default": False},
    {"id": "LibreYOLONASs.pt", "label": "YOLO-NAS-s", "family": "YOLO-NAS", "default": False},
    {"id": "LibreYOLOXn.pt", "label": "YOLOX-n", "family": "YOLOX", "default": False},
    {"id": "LibreYOLO7b.pt", "label": "YOLOv7-b", "family": "YOLOv7", "default": False},
    {"id": "LibreRTMDett.pt", "label": "RTMDet-t", "family": "RTMDet", "default": False},
    {"id": "LibrePICODETs.pt", "label": "PicoDet-s", "family": "PicoDet", "default": False},
]

PRESETS: list[Preset] = [Preset.model_validate(row) for row in _PRESET_ROWS]
