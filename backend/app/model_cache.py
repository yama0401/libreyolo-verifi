from __future__ import annotations

import time
from typing import Any

from libreyolo import LibreYOLO


class ModelCache:
    def __init__(self) -> None:
        self._models: dict[str, object] = {}

    def get(self, checkpoint: str) -> Any:
        model, _ = self.get_with_timing(checkpoint)
        return model

    def get_with_timing(self, checkpoint: str) -> tuple[object, float]:
        if checkpoint in self._models:
            return self._models[checkpoint], 0.0
        t0 = time.perf_counter()
        model = LibreYOLO(checkpoint)
        ms = (time.perf_counter() - t0) * 1000.0
        self._models[checkpoint] = model
        return model, ms

    def evict(self, checkpoint: str) -> None:
        self._models.pop(checkpoint, None)