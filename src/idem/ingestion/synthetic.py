"""Synthetic frame adapter for tests and the stub demo (no personal data).

Each frame changes only a corner block outside the aligned face region, so the
stub embedder sees the same face crop while the frame hash stays distinct.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta
from typing import Literal

import cv2
import numpy as np

from idem.common.time import effective_time, utcnow
from idem.common.types import Frame, SourceHealth
from idem.ingestion.base import frame_hash


def synthetic_image(seed: int, width: int = 320, height: int = 240) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    img = np.zeros((height, width, 3), dtype=np.uint8)
    bg = rng.integers(40, 170, size=3)
    img[:, :] = bg.astype(np.uint8)
    cx, cy = width // 2, height // 2
    axes = (width // 8, height // 6)
    skin = rng.integers(120, 235, size=3).astype(np.uint8)
    cv2.ellipse(img, (cx, cy), axes, 0, 0, 360, tuple(int(v) for v in skin), -1)
    eye_color = (30, 30, 30)
    cv2.circle(img, (cx - axes[0] // 2, cy - axes[1] // 3), max(2, width // 60), eye_color, -1)
    cv2.circle(img, (cx + axes[0] // 2, cy - axes[1] // 3), max(2, width // 60), eye_color, -1)
    mouth_color = (40, 20, 120)
    cv2.ellipse(
        img,
        (cx, cy + axes[1] // 3),
        (axes[0] // 2, axes[1] // 6),
        0,
        0,
        180,
        mouth_color,
        max(1, width // 120),
    )
    return img


def synthetic_frame(seed: int, frame_index: int) -> np.ndarray:
    img = synthetic_image(seed)
    # Corner mark outside the aligned face crop: distinct frame hash, same face crop.
    value = 10 + (frame_index * 37) % 240
    img[0:20, 0:20] = value
    img[0:20, 20:40] = 255 - value
    return img


class SyntheticAdapter:
    """Deterministic synthetic source for demos and tests."""

    def __init__(
        self,
        source_id: str = "synthetic-01",
        *,
        seed: int = 1,
        n_frames: int = 4,
        fps: float = 4.0,
        source_type: Literal["camera", "drone", "file", "unknown"] = "file",
        zone: str | None = "test-zone",
        start_time: datetime | None = None,
        clock_offset_s: float = 0.0,
        data_origin: str = "development",
        seeds: list[int] | None = None,
    ) -> None:
        self.source_id = source_id
        self.source_type = source_type
        self.seed = seed
        self.n_frames = n_frames
        self.fps = fps
        self.zone = zone
        self.start_time = start_time or utcnow()
        self.clock_offset_s = clock_offset_s
        self.data_origin = data_origin
        self.seeds = seeds
        self._health = SourceHealth(source_id=source_id, ok=True)

    def frames(self) -> Iterator[Frame]:
        emitted = 0
        for index in range(self.n_frames):
            seed = self.seeds[index % len(self.seeds)] if self.seeds else self.seed
            image = synthetic_frame(seed, index)
            timestamp = self.start_time + timedelta(seconds=index / max(self.fps, 1e-6))
            emitted += 1
            yield Frame(
                source_id=self.source_id,
                source_type=self.source_type,
                timestamp=timestamp,
                effective_time=effective_time(timestamp, self.clock_offset_s),
                frame_hash=frame_hash(image),
                image=image,
                index=index,
                source_clock_offset_s=self.clock_offset_s,
                metadata={
                    "frame_ref": f"synthetic://{self.source_id}/{index}",
                    "zone": self.zone,
                    "data_origin": self.data_origin,
                    "adapter": "synthetic",
                },
            )
        self._health = SourceHealth(source_id=self.source_id, ok=True, frames_emitted=emitted)

    def health(self) -> SourceHealth:
        return self._health
