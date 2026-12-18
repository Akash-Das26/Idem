"""Detector and quality-gate interfaces (swappable behind Protocols)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from idem.common.types import FaceDetection


@dataclass(frozen=True)
class QualityProfile:
    name: str
    min_face_px: float
    max_yaw: float
    max_pitch: float
    blur_floor: float
    min_score: float
    low_quality_floor: float
    min_det_conf: float = 0.5


@dataclass(frozen=True)
class QualityResult:
    state: str  # usable | low_quality | insufficient
    score: float
    face_size_px: tuple[float, float]
    blur_score: float
    occlusion_score: float
    pose: dict[str, float]
    issues: list[str] = field(default_factory=list)

    @property
    def passed_gate(self) -> bool:
        return self.state != "insufficient"


class Detector(Protocol):
    version: str

    def detect(self, frame: np.ndarray) -> list[FaceDetection]: ...


class QualityGate(Protocol):
    version: str

    def assess(
        self, frame: np.ndarray, det: FaceDetection, profile: QualityProfile
    ) -> QualityResult: ...


def as_bgr(frame: Any) -> np.ndarray:
    """Normalize any frame to an (H, W, 3) uint8 BGR numpy array."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr
