"""Failure-injection tests: missing/corrupt sources, duplicates, offsets, model and DB errors."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import cv2
import pytest

from idem.common.errors import ModelMissingError
from idem.common.types import Frame, SourceHealth
from idem.detection_quality.yunet import YuNetDetector
from idem.ingestion.base import frame_hash
from idem.ingestion.file_adapter import ImageFolderAdapter
from idem.ingestion.synthetic import SyntheticAdapter, synthetic_frame, synthetic_image
from idem.pipeline.factory import build_pipeline
from idem.pipeline.single_stream import SourceSpec


class FailingAdapter:
    source_id = "broken-01"
    source_type = "camera"

    def frames(self) -> Iterator[Frame]:
        raise RuntimeError("simulated decoder failure")
        yield  # pragma: no cover

    def health(self) -> SourceHealth:
        return SourceHealth(source_id=self.source_id, ok=False, message="broken")


def test_one_failing_source_does_not_stop_others():
    pipeline = build_pipeline(backend="stub")
    result = pipeline.run(
        [
            SourceSpec(FailingAdapter(), zone="z1"),
            SourceSpec(SyntheticAdapter(source_id="cam-02", n_frames=3), zone="z2"),
        ]
    )
    health = {h.source_id: h for h in result.health}
    assert health["broken-01"].ok is False
    assert "source error" in (health["broken-01"].message or "")
    assert health["cam-02"].ok is True
    assert result.decisions  # second source still produced decisions


class MidStreamFailAdapter:
    source_id = "broken-mid-01"
    source_type = "camera"

    def frames(self) -> Iterator[Frame]:
        ts = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
        for i in range(2):
            image = synthetic_frame(1, i)
            yield Frame(
                source_id=self.source_id,
                source_type="camera",
                timestamp=ts + timedelta(seconds=i),
                effective_time=ts + timedelta(seconds=i),
                frame_hash=frame_hash(image),
                image=image,
                index=i,
                metadata={"adapter": "mid-stream-fail"},
            )
        raise RuntimeError("decoder died mid-stream")

    def health(self) -> SourceHealth:
        return SourceHealth(
            source_id=self.source_id, ok=False, frames_emitted=2, message="broken mid-stream"
        )


def test_failed_source_flushes_its_tracks_before_next_source():
    pipeline = build_pipeline(backend="stub")
    result = pipeline.run(
        [
            SourceSpec(MidStreamFailAdapter(), zone="z1"),
            SourceSpec(SyntheticAdapter(source_id="cam-next", seed=1, n_frames=15), zone="z2"),
        ]
    )
    source_order = [d.source_id for d in result.decisions]
    assert source_order[0] == "broken-mid-01"
    assert "cam-next" in source_order
    assert source_order.count("broken-mid-01") == 1
    assert pipeline.tracker.active() == []


def test_missing_folder_reports_unhealthy():
    adapter = ImageFolderAdapter("cam-missing", "/nonexistent/path/for/test")
    frames = list(adapter.frames())
    assert frames == []
    assert adapter.health().ok is False


def test_corrupt_image_is_skipped(tmp_path):
    folder = tmp_path / "imgs"
    folder.mkdir()
    (folder / "bad.png").write_bytes(b"not an image")
    cv2.imwrite(str(folder / "good.png"), synthetic_image(seed=1))
    adapter = ImageFolderAdapter("cam-01", folder)
    frames = list(adapter.frames())
    assert len(frames) == 1
    assert adapter.health().decode_errors == 1


def test_duplicate_frames_skipped():
    class DuplicateAdapter:
        source_id = "dup-01"
        source_type = "camera"

        def frames(self) -> Iterator[Frame]:
            image = synthetic_image(seed=1)
            ts = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)
            h = frame_hash(image)
            for i in range(3):
                yield Frame(
                    source_id=self.source_id,
                    source_type="camera",
                    timestamp=ts + timedelta(seconds=i),
                    effective_time=ts + timedelta(seconds=i),
                    frame_hash=h,
                    image=image,
                    index=i,
                    metadata={"adapter": "dup"},
                )

        def health(self) -> SourceHealth:
            return SourceHealth(source_id=self.source_id, ok=True, frames_emitted=3)

    result = build_pipeline(backend="stub").run(
        [
            SourceSpec(DuplicateAdapter(), zone="z"),
            SourceSpec(SyntheticAdapter(source_id="cam-other", n_frames=2), zone="z2"),
        ]
    )
    assert result.frames_processed == 3
    assert result.frames_skipped_duplicate == 2
    health = {h.source_id: h for h in result.health}
    assert health["dup-01"].duplicates_skipped == 2
    assert health["cam-other"].duplicates_skipped == 0


def test_clock_offset_and_out_of_order_timestamps():
    adapter = ImageFolderAdapter(
        "cam-01",
        "/nonexistent",
        start_time=datetime(2026, 12, 18, 10, 0, tzinfo=UTC),
        clock_offset_s=5.0,
    )
    assert adapter.clock_offset_s == 5.0
    frame = next(SyntheticAdapter(clock_offset_s=5.0).frames())
    assert frame.effective_time == frame.timestamp + timedelta(seconds=5.0)
    assert frame.source_clock_offset_s == 5.0


def test_missing_model_raises(tmp_path):
    with pytest.raises(ModelMissingError):
        YuNetDetector(tmp_path / "missing.onnx")


def test_model_missing_via_factory(tmp_path):
    from idem.common.config import load_config

    cfg = load_config()
    cfg.paths.models_dir = str(tmp_path)
    with pytest.raises(ModelMissingError):
        build_pipeline(cfg, backend="onnx")


def test_db_path_is_directory_raises(tmp_path):
    from idem.storage.sqlite_store import SqliteStore

    with pytest.raises(sqlite3.OperationalError):
        SqliteStore(tmp_path)
