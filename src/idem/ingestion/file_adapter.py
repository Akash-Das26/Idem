"""File-based adapters: image folder, video file and recorded-drone footage.

Each adapter is one source node. Source metadata stays inside the adapter; the
downstream pipeline sees only normalized Frames and Observations.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import cv2

from idem.common.time import effective_time, utcnow
from idem.common.types import Frame, SourceHealth
from idem.ingestion.base import InputAdapter, frame_hash

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ImageFolderAdapter:
    """Replays a folder of images as one simulated source with spaced timestamps."""

    def __init__(
        self,
        source_id: str,
        folder: str | Path,
        *,
        source_type: Literal["camera", "drone", "file", "unknown"] = "file",
        zone: str | None = None,
        fps: float = 4.0,
        start_time: datetime | None = None,
        clock_offset_s: float = 0.0,
        data_origin: str = "development",
        max_frames: int | None = None,
    ) -> None:
        self.source_id = source_id
        self.source_type = source_type
        self.folder = Path(folder)
        self.zone = zone
        self.fps = float(fps)
        self.start_time = start_time or utcnow()
        self.clock_offset_s = float(clock_offset_s)
        self.data_origin = data_origin
        self.max_frames = max_frames
        self._health = SourceHealth(source_id=source_id, ok=True)
        self._emitted = 0
        self._decode_errors = 0

    def _paths(self) -> list[Path]:
        if not self.folder.exists() or not self.folder.is_dir():
            return []
        return sorted(
            p for p in self.folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    def frames(self) -> Iterator[Frame]:
        paths = self._paths()
        if not paths:
            self._health = SourceHealth(
                source_id=self.source_id,
                ok=False,
                message=f"no readable images in {self.folder}",
            )
            return
        for index, path in enumerate(paths):
            if self.max_frames is not None and index >= self.max_frames:
                break
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                self._decode_errors += 1
                continue
            capture = self.start_time + timedelta(seconds=index / max(self.fps, 1e-6))
            eff = effective_time(capture, self.clock_offset_s)
            self._emitted += 1
            yield Frame(
                source_id=self.source_id,
                source_type=self.source_type,
                timestamp=capture,
                effective_time=eff,
                frame_hash=frame_hash(image),
                image=image,
                index=index,
                source_clock_offset_s=self.clock_offset_s,
                metadata={
                    "frame_ref": str(path),
                    "zone": self.zone,
                    "data_origin": self.data_origin,
                    "adapter": "file-image-folder",
                },
            )
        self._health = SourceHealth(
            source_id=self.source_id,
            ok=self._decode_errors == 0,
            frames_emitted=self._emitted,
            decode_errors=self._decode_errors,
            message="ok" if self._decode_errors == 0 else "some images failed to decode",
        )

    def health(self) -> SourceHealth:
        return self._health


class VideoFileAdapter:
    """Replays a recorded video file as one source, sampling at target fps."""

    def __init__(
        self,
        source_id: str,
        path: str | Path,
        *,
        source_type: Literal["camera", "drone", "file", "unknown"] = "file",
        zone: str | None = None,
        target_fps: float = 4.0,
        start_time: datetime | None = None,
        clock_offset_s: float = 0.0,
        data_origin: str = "development",
        max_frames: int | None = None,
        drone_metadata: dict[str, float | str] | None = None,
    ) -> None:
        self.source_id = source_id
        self.source_type = source_type
        self.path = Path(path)
        self.zone = zone
        self.target_fps = float(target_fps)
        self.start_time = start_time or utcnow()
        self.clock_offset_s = float(clock_offset_s)
        self.data_origin = data_origin
        self.max_frames = max_frames
        self.drone_metadata = drone_metadata or {}
        self._health = SourceHealth(source_id=source_id, ok=True)
        self._emitted = 0
        self._decode_errors = 0

    def frames(self) -> Iterator[Frame]:
        if not self.path.exists():
            self._health = SourceHealth(
                source_id=self.source_id, ok=False, message=f"video missing: {self.path}"
            )
            return
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            self._health = SourceHealth(
                source_id=self.source_id, ok=False, message=f"cannot open video: {self.path}"
            )
            return
        native_fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        if not native_fps or native_fps <= 0:
            native_fps = 25.0
        step = max(1, int(round(native_fps / max(self.target_fps, 1e-6))))
        frame_index = 0
        emitted = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index % step == 0:
                    if self.max_frames is not None and emitted >= self.max_frames:
                        break
                    timestamp = self.start_time + timedelta(seconds=frame_index / native_fps)
                    eff = effective_time(timestamp, self.clock_offset_s)
                    metadata: dict[str, object] = {
                        "frame_ref": f"{self.path}#frame={frame_index}",
                        "zone": self.zone,
                        "data_origin": self.data_origin,
                        "adapter": "file-video",
                    }
                    metadata.update(self.drone_metadata)
                    self._emitted += 1
                    emitted += 1
                    yield Frame(
                        source_id=self.source_id,
                        source_type=self.source_type,
                        timestamp=timestamp,
                        effective_time=eff,
                        frame_hash=frame_hash(frame),
                        image=frame,
                        index=frame_index,
                        source_clock_offset_s=self.clock_offset_s,
                        metadata=metadata,
                    )
                frame_index += 1
        finally:
            capture.release()
        self._health = SourceHealth(
            source_id=self.source_id,
            ok=True,
            frames_emitted=self._emitted,
            decode_errors=self._decode_errors,
            message="ok",
        )

    def health(self) -> SourceHealth:
        return self._health


class DroneRecordedAdapter(VideoFileAdapter):
    """Drone source adapter: recorded/authorized footage only; no live flight control.

    Adds mobile metadata (optional approximate position/heading) and uses the
    stricter drone quality profile selected by config in the pipeline.
    """

    def __init__(self, source_id: str, path: str | Path, **kwargs: object) -> None:
        kwargs.setdefault("source_type", "drone")
        super().__init__(source_id, path, **kwargs)  # type: ignore[arg-type]


class RealtimePacedAdapter:
    """Play a recorded adapter at its nominal frame rate in wall time.

    Wraps any InputAdapter. Frame i is released at start + i / fps. If the
    consumer falls behind, late frames are counted and released immediately.
    """

    def __init__(
        self,
        adapter: InputAdapter,
        fps: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be a positive finite number")
        self.adapter = adapter
        self.source_id = adapter.source_id
        self.source_type = adapter.source_type
        self.fps = float(fps)
        self._clock = clock
        self._sleep = sleep
        self.late_frames = 0

    def frames(self) -> Iterator[Frame]:
        start = self._clock()
        for index, frame in enumerate(self.adapter.frames()):
            due = start + index / self.fps
            delay = due - self._clock()
            if delay > 0:
                self._sleep(delay)
            elif index > 0:
                self.late_frames += 1
            yield frame

    def health(self) -> SourceHealth:
        return self.adapter.health()


def nearby_duplicate(previous_hash: str | None, current_hash: str) -> bool:
    """Near-duplicate frame skip by frame hash."""
    return previous_hash is not None and previous_hash == current_hash


def cpu_percent_sample(interval: float = 0.2) -> float:
    """Best-effort CPU load percentage for adaptive sampling (no extra deps)."""
    try:
        load = cv2.getTickCount()  # keeps cv2 imported for adapter module consistency
        del load
        with open("/proc/loadavg", encoding="utf-8") as handle:
            one_min = float(handle.read().split()[0])
        cpu_count = max(1, len(__import__("os").sched_getaffinity(0)))
        return min(100.0, 100.0 * one_min / cpu_count)
    except Exception:
        time.sleep(interval)
        return 0.0
