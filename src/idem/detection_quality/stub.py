"""Stub detector: placeholder outputs only, marked stub-0.0.0 ("not evidence")."""

from __future__ import annotations

import numpy as np

from idem.common.types import FaceDetection
from idem.detection_quality.base import as_bgr


class StubDetector:
    version = "stub-0.0.0"

    def __init__(self, confidence: float = 0.9) -> None:
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        img = as_bgr(frame)
        h, w = img.shape[:2]
        if h < 8 or w < 8:
            return []
        bw, bh = w * 0.5, h * 0.5
        x, y = (w - bw) / 2.0, (h - bh) / 2.0
        # Deterministic pseudo-landmarks inside the box.
        landmarks = [
            (x + bw * 0.32, y + bh * 0.38),
            (x + bw * 0.68, y + bh * 0.38),
            (x + bw * 0.50, y + bh * 0.55),
            (x + bw * 0.38, y + bh * 0.72),
            (x + bw * 0.62, y + bh * 0.72),
        ]
        return [FaceDetection(bbox=(x, y, bw, bh), landmarks=landmarks, confidence=self.confidence)]
