from __future__ import annotations

from pydantic import BaseModel, Field


class Preset(BaseModel):
    id: str
    label: str
    family: str
    default: bool = False


class Detection(BaseModel):
    label: str
    conf: float
    xyxy: list[float] = Field(min_length=4, max_length=4)


class CompareResult(BaseModel):
    model: str
    inference_ms: float | None = None
    annotated_jpeg_base64: str | None = None
    detections: list[Detection] = Field(default_factory=list)
    error: str | None = None


class SmokeResult(BaseModel):
    model: str
    load_ok: bool
    load_ms: float | None = None
    infer_ok: bool
    infer_ms: float | None = None
    num_detections: int = 0
    error: str | None = None


class ModelsResponse(BaseModel):
    presets: list[Preset]
    device: str