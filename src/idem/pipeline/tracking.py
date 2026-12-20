"""Simple per-source IoU tracker with quality-weighted embedding aggregation.

Tracks never merge across sources by assumption. Cross-source linking happens
only in the matcher (docs/05, docs/07).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from idem.common.types import FaceDetection
from idem.embedding.base import l2_normalize


@dataclass
class Track:
    track_id: str
    source_id: str
    bbox: tuple[float, float, float, float]
    first_frame_index: int
    last_frame_index: int
    hits: int = 1
    embeddings: list[tuple[np.ndarray, float, str]] = field(default_factory=list)
    last_emitted_hit: int = 0
    last_quality_state: str = "usable"
    last_effective_time: datetime | None = None

    def add_embedding(
        self, embedding: np.ndarray, quality_score: float, observation_id: str
    ) -> None:
        self.embeddings.append(
            (np.asarray(embedding, dtype=np.float32), float(quality_score), observation_id)
        )

    def aggregate_embedding(self, best_n: int = 5) -> np.ndarray | None:
        """Quality-weighted mean of the best N embeddings, re-L2-normalized."""
        if not self.embeddings:
            return None
        best = sorted(self.embeddings, key=lambda item: item[1], reverse=True)[: max(1, best_n)]
        weights = np.asarray([max(item[1], 1e-6) for item in best], dtype=np.float32)
        vectors = np.stack([item[0] for item in best]).astype(np.float32)
        mean = (vectors * weights[:, None]).sum(axis=0) / weights.sum()
        return l2_normalize(mean)

    def observation_ids(self) -> list[str]:
        return [item[2] for item in self.embeddings]


class IouTracker:
    def __init__(
        self,
        iou_min: float = 0.3,
        max_age_frames: int = 12,
        min_hits: int = 2,
        best_n: int = 5,
        emit_every_k: int = 10,
    ) -> None:
        self.iou_min = float(iou_min)
        self.max_age_frames = int(max_age_frames)
        self.min_hits = int(min_hits)
        self.best_n = int(best_n)
        self.emit_every_k = int(emit_every_k)
        self._tracks: dict[str, Track] = {}
        self._ended: list[Track] = []
        self._sequence = 0

    def update(
        self, source_id: str, frame_index: int, detections: list[FaceDetection]
    ) -> list[tuple[Track, int]]:
        """Associate detections with active tracks; return (track, detection_index) pairs."""
        active = [t for t in self._tracks.values() if t.source_id == source_id]
        pairs: list[tuple[float, int, str]] = []
        for track in active:
            for det_index, det in enumerate(detections):
                iou = FaceDetection(track.bbox, [], 1.0).iou(det)
                if iou >= self.iou_min:
                    pairs.append((iou, det_index, track.track_id))
        pairs.sort(key=lambda item: item[0], reverse=True)
        used_tracks: set[str] = set()
        used_dets: set[int] = set()
        assignments: dict[int, Track] = {}
        for _, det_index, track_id in pairs:
            if track_id in used_tracks or det_index in used_dets:
                continue
            used_tracks.add(track_id)
            used_dets.add(det_index)
            assignments[det_index] = self._tracks[track_id]

        result: list[tuple[Track, int]] = []
        for det_index, det in enumerate(detections):
            assigned = assignments.get(det_index)
            if assigned is None:
                self._sequence += 1
                new_track = Track(
                    track_id=f"{source_id}-t{self._sequence:04d}",
                    source_id=source_id,
                    bbox=det.bbox,
                    first_frame_index=frame_index,
                    last_frame_index=frame_index,
                )
                self._tracks[new_track.track_id] = new_track
                track = new_track
            else:
                track = assigned
                track.bbox = det.bbox
                track.last_frame_index = frame_index
                track.hits += 1
            result.append((track, det_index))
        self._ended.extend(self.expire(frame_index))
        return result

    def pop_ended(self) -> list[Track]:
        """Return and clear tracks that expired since the last pop."""
        ended = self._ended
        self._ended = []
        return ended

    def expire(self, frame_index: int) -> list[Track]:
        """Drop stale tracks; return the tracks that have ended."""
        ended = []
        for track_id, track in list(self._tracks.items()):
            if frame_index - track.last_frame_index > self.max_age_frames:
                ended.append(track)
                del self._tracks[track_id]
        return ended

    def should_emit(self, track: Track, *, ending: bool = False) -> bool:
        if track.hits < self.min_hits or not track.embeddings:
            return False
        if track.last_emitted_hit >= track.hits:
            return False
        if ending:
            return True
        return (track.hits - track.last_emitted_hit) >= self.emit_every_k

    def mark_emitted(self, track: Track) -> None:
        track.last_emitted_hit = track.hits

    def active(self, source_id: str | None = None) -> list[Track]:
        if source_id is None:
            return list(self._tracks.values())
        return [t for t in self._tracks.values() if t.source_id == source_id]

    def flush_all(self) -> list[Track]:
        tracks = list(self._tracks.values()) + self._ended
        self._tracks.clear()
        self._ended = []
        return tracks
