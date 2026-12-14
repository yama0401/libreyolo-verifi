from __future__ import annotations

from types import SimpleNamespace

import pytest


class FakeLibreYOLO:
    def __init__(self, name: str) -> None:
        self.name = name
        if "MISSING" in name:
            raise RuntimeError("not found")

    def __call__(
        self,
        source,
        conf: float = 0.25,
        iou: float = 0.45,
        **kwargs,
    ):
        del source, conf, iou, kwargs
        box = SimpleNamespace(cls=0, conf=0.8, xyxy=[[1.0, 2.0, 3.0, 4.0]])
        return SimpleNamespace(boxes=[box], names={0: "person"})


@pytest.fixture
def monkeypatch_libreyolo(monkeypatch):
    monkeypatch.setattr("backend.app.model_cache.LibreYOLO", FakeLibreYOLO)