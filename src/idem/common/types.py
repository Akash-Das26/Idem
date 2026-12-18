"""Shared light-weight value types."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class Frame:
    """Normalized frame produced by any input adapter."""

    source_id: str
    source_type: str
    timestamp: datetime  # capture time as reported by the source clock
    effective_time: datetime  # timestamp + clock offset (D-07)
    frame_hash: str  # sha1 of downscaled gray frame (dedupe only)
    image: Any  # numpy ndarray (H, W, 3) BGR for real adapters
    index: int = 0
    source_clock_offset_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceHealth:
    source_id: str
    ok: bool
    frames_emitted: int = 0
    dropped_frames: int = 0
    duplicates_skipped: int = 0
    decode_errors: int = 0
    message: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "ok": self.ok,
            "frames_emitted": self.frames_emitted,
            "dropped_frames": self.dropped_frames,
            "duplicates_skipped": self.duplicates_skipped,
            "decode_errors": self.decode_errors,
            "message": self.message,
        }


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[float, float, float, float]  # x, y, width, height
    landmarks: list[tuple[float, float]]  # 5 points
    confidence: float

    def iou(self, other: FaceDetection) -> float:
        return box_iou(self.bbox, other.bbox)


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0
