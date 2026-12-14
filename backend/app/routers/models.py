from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.presets import PRESETS
from backend.app.types import ModelsResponse, Preset

router = APIRouter(prefix="/api", tags=["models"])


def _device_string() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@router.get("/models", response_model=ModelsResponse)
def list_models(_request: Request) -> ModelsResponse:
    return ModelsResponse(presets=list[Preset](PRESETS), device=_device_string())