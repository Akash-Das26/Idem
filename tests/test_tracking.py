"""IoU tracker and aggregation tests."""

from __future__ import annotations

import numpy as np

from idem.common.types import FaceDetection
from idem.pipeline.tracking import IouTracker


def det(x: float, y: float = 10.0, w: float = 50.0, h: float = 50.0) -> FaceDetection:
    return FaceDetection((x, y, w, h), [(x, y)] * 5, 0.9)


def test_tracker_associates_by_iou_and_counts_hits():
    tracker = IouTracker(iou_min=0.3, max_age_frames=5, min_hits=2, emit_every_k=2)
    first = tracker.update("cam-01", 0, [det(10)])
    track = first[0][0]
    assert track.hits == 1
    second = tracker.update("cam-01", 1, [det(12)])
    assert second[0][0].track_id == track.track_id
    assert second[0][0].hits == 2
    second[0][0].add_embedding(np.array([1.0, 0.0], dtype=np.float32), 0.9, "obs-1")
    assert tracker.should_emit(second[0][0]) is True


def test_tracker_creates_new_track_for_far_detection():
    tracker = IouTracker(iou_min=0.3)
    t1 = tracker.update("cam-01", 0, [det(10)])[0][0]
    t2 = tracker.update("cam-01", 1, [det(200)])[0][0]
    assert t1.track_id != t2.track_id


def test_tracker_expires_stale_tracks():
    tracker = IouTracker(iou_min=0.3, max_age_frames=2)
    tracker.update("cam-01", 0, [det(10)])
    assert len(tracker.active("cam-01")) == 1
    tracker.update("cam-01", 5, [])
    assert tracker.active("cam-01") == []


def test_quality_weighted_aggregation():
    tracker = IouTracker(iou_min=0.3, min_hits=2, best_n=2)
    track = tracker.update("cam-01", 0, [det(10)])[0][0]
    low = np.array([1.0, 0.0], dtype=np.float32)
    high = np.array([0.0, 1.0], dtype=np.float32)
    track.add_embedding(low, 0.1, "obs-1")
    track.add_embedding(high, 0.9, "obs-2")
    agg = track.aggregate_embedding(best_n=2)
    assert agg is not None
    assert np.isclose(np.linalg.norm(agg), 1.0, atol=1e-5)
    assert agg[1] > agg[0]
    assert track.observation_ids() == ["obs-1", "obs-2"]


def test_tracker_retains_expired_tracks_for_ended_emission() -> None:
    tracker = IouTracker(iou_min=0.3, max_age_frames=2)
    first = tracker.update("cam-01", 0, [det(10)])[0][0]
    tracker.update("cam-01", 5, [det(200)])
    ended = tracker.pop_ended()
    assert [t.track_id for t in ended] == [first.track_id]
    assert tracker.pop_ended() == []


def test_tracker_flush_includes_pending_ended_tracks() -> None:
    tracker = IouTracker(iou_min=0.3, max_age_frames=2)
    tracker.update("cam-01", 0, [det(10)])
    tracker.update("cam-01", 5, [det(200)])
    flushed = tracker.flush_all()
    assert len(flushed) == 2
    assert tracker.flush_all() == []
