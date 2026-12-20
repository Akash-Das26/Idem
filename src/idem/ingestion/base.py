"""Input adapter interface and shared frame helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Protocol

import cv2
import numpy as np

from idem.common.types import Frame, SourceHealth
from idem.detection_quality.base import as_bgr


class InputAdapter(Protocol):
    source_id: str
    source_type: str

    def frames(self) -> Iterator[Frame]: ...
    def health(self) -> SourceHealth: ...


def frame_hash(image: np.ndarray, size: int = 32) -> str:
    """SHA1 of a downscaled grayscale frame; used for near-duplicate skipping only."""
    img = as_bgr(image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (int(size), int(size)), interpolation=cv2.INTER_AREA)
    return hashlib.sha1(small.tobytes(), usedforsecurity=False).hexdigest()


def append_health(
    results: list[SourceHealth],
    *,
    source_id: str,
    ok: bool,
    frames_emitted: int = 0,
    dropped_frames: int = 0,
    duplicates_skipped: int = 0,
    decode_errors: int = 0,
    message: str | None = None,
) -> SourceHealth:
    health = SourceHealth(
        source_id=source_id,
        ok=ok,
        frames_emitted=frames_emitted,
        dropped_frames=dropped_frames,
        duplicates_skipped=duplicates_skipped,
        decode_errors=decode_errors,
        message=message,
    )
    results.append(health)
    return health
