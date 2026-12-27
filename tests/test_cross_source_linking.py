"""Cross-source linking tests: calibration, provenance, metrics, pipeline rules."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from idem.anomaly.rules import AnomalyEngine
from idem.common.config import CrossSourceConfig, load_config, load_zones
from idem.common.decision import LinkCalibration, PolicyConfig, UncalibratedPolicy
from idem.common.errors import ConfigError
from idem.common.types import FaceDetection, Frame, SourceHealth
from idem.detection_quality.base import QualityProfile, QualityResult
from idem.evaluation.calibration import (
    CalibrationError,
    calibrate_link,
    load_link_calibration,
    write_link_calibration,
)
from idem.evaluation.linking import evaluate_link_threshold, summarize_link_events
from idem.gallery.memory import InMemoryGallery, RecentObservationStore
from idem.pipeline.factory import apply_calibration, apply_link_calibration
from idem.pipeline.single_stream import SingleStreamPipeline, SourceSpec

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)
LINK_FIELDS: dict[str, Any] = {
    "t_link": 0.75,
    "calibration_id": "link-test-0001",
    "dataset_hash": "celebA",
    "split_hash": "split-test",
    "model_version": "test-embedder@1",
    "evidence_level": "development",
}


class ColorDetector:
    version = "test-detector@1"

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        landmarks = [(38.0, 52.0), (74.0, 52.0), (56.0, 72.0), (42.0, 92.0), (71.0, 92.0)]
        return [FaceDetection(bbox=(8.0, 8.0, 96.0, 96.0), landmarks=landmarks, confidence=0.99)]


class UsableGate:
    version = "test-gate@1"

    def assess(
        self, frame: np.ndarray, det: FaceDetection, profile: QualityProfile
    ) -> QualityResult:
        return QualityResult(
            state="usable",
            score=0.95,
            face_size_px=(96.0, 96.0),
            blur_score=0.9,
            occlusion_score=0.0,
            pose={"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0},
            issues=[],
        )


class ColorEmbedder:
    version = "test-embedder@1"
    dim = 128

    def embed(self, crops: np.ndarray) -> np.ndarray:
        arr = np.asarray(crops, dtype=np.float32)
        means = arr.reshape(arr.shape[0], -1, 3).mean(axis=1)
        vectors = np.zeros((arr.shape[0], self.dim), dtype=np.float32)
        vectors[:, :3] = means
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        result: np.ndarray = (vectors / norms).astype(np.float32)
        return result


class ColorAdapter:
    source_type = "camera"

    def __init__(
        self,
        source_id: str,
        color: tuple[int, int, int],
        start: datetime,
        *,
        n_frames: int = 2,
        fps: float = 4.0,
    ) -> None:
        self.source_id = source_id
        self.color = color
        self.start = start
        self.n_frames = n_frames
        self.fps = fps

    def frames(self) -> Iterator[Frame]:
        for index in range(self.n_frames):
            ts = self.start + timedelta(seconds=index / self.fps)
            image = np.full((112, 112, 3), self.color, dtype=np.uint8)
            digest = hashlib.sha256(f"{self.source_id}-{index}".encode()).hexdigest()
            yield Frame(
                source_id=self.source_id,
                source_type="camera",
                timestamp=ts,
                effective_time=ts,
                frame_hash=digest,
                image=image,
                index=index,
                metadata={"adapter": "test"},
            )

    def health(self) -> SourceHealth:
        return SourceHealth(source_id=self.source_id, ok=True, frames_emitted=self.n_frames)


def _make_pipeline(
    cfg: Any,
    *,
    gallery: InMemoryGallery | None = None,
    policy: PolicyConfig | UncalibratedPolicy | None = None,
    window_minutes: float = 30.0,
) -> SingleStreamPipeline:
    zones = load_zones(ROOT / "configs" / "zones.yaml")
    engine = AnomalyEngine(cfg.anomaly, zones, clock=lambda: T0)
    return SingleStreamPipeline(
        cfg,
        ColorDetector(),
        UsableGate(),
        ColorEmbedder(),
        gallery or InMemoryGallery(),
        policy or UncalibratedPolicy(),
        zones=zones,
        anomaly_engine=engine,
        recent_store=RecentObservationStore(window_minutes),
        clock=lambda: T0,
    )


def test_link_threshold_metrics_count_false_and_missed_links() -> None:
    result = evaluate_link_threshold([0.9, 0.8, 0.7], [0.6, 0.2], t_link=0.75)
    assert result["true_links"] == 2
    assert result["missed_links"] == 1
    assert result["false_links"] == 0
    assert result["missed_link_rate"] == pytest.approx(1 / 3)
    low = evaluate_link_threshold([0.9, 0.8], [0.8, 0.3], t_link=0.75)
    assert low["false_links"] == 1
    assert low["false_link_rate"] == 0.5
    assert low["precision"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        evaluate_link_threshold([], [0.1], t_link=0.5)
    with pytest.raises(ValueError):
        evaluate_link_threshold([1.5], [0.1], t_link=0.5)
    with pytest.raises(ValueError):
        evaluate_link_threshold([0.9], [0.1], t_link=2.0)


def test_summarize_link_events_reports_false_missed_and_rules() -> None:
    links = [
        {
            "source_id": "cam-b",
            "track_id": "b-t1",
            "linked_source_id": "cam-a",
            "linked_track_id": "a-t1",
            "time_delta_s": 2.0,
            "transitive": False,
        },
        {
            "source_id": "cam-d",
            "track_id": "d-t1",
            "linked_source_id": "cam-c",
            "linked_track_id": "c-t1",
            "time_delta_s": 1.0,
            "transitive": False,
        },
    ]
    expected = [
        ("cam-b", "b-t1", "cam-a", "a-t1"),
        ("cam-e", "e-t1", "cam-d", "d-t1"),
    ]
    summary = summarize_link_events(links, expected, window_s=30.0)
    assert summary["true_links"] == 1
    assert summary["false_links"] == 1
    assert summary["missed_links"] == 1
    assert summary["non_transitive"] is True
    assert summary["within_time_window"] is True
    assert summary["false_link_keys"] == [("cam-d", "d-t1", "cam-c", "c-t1")]
    assert summary["missed_link_keys"] == [("cam-e", "e-t1", "cam-d", "d-t1")]
    outside = summarize_link_events(
        [{**links[0], "time_delta_s": 31.0}], expected[:1], window_s=30.0
    )
    assert outside["within_time_window"] is False
    transitive = summarize_link_events(
        [{**links[0], "transitive": True}], expected[:1], window_s=30.0
    )
    assert transitive["non_transitive"] is False
    with pytest.raises(ValueError):
        summarize_link_events(links, expected, window_s=0.0)


def test_link_calibration_requires_separate_provenance() -> None:
    with pytest.raises(ValidationError):
        CrossSourceConfig(t_link=0.5)
    with pytest.raises(ValidationError):
        CrossSourceConfig(**{**LINK_FIELDS, "evidence_level": "production"})
    with pytest.raises(ValidationError):
        CrossSourceConfig(window_minutes=0.0)
    cfg = CrossSourceConfig(**LINK_FIELDS)
    assert cfg.t_link == 0.75
    assert cfg.calibration_id == "link-test-0001"
    default = load_config()
    assert default.matching.cross_source.t_link is None
    assert default.matching.cross_source.calibration_id is None


def test_link_calibration_dataclass_rejects_bad_values() -> None:
    with pytest.raises(ConfigError):
        LinkCalibration.from_mapping(None)
    with pytest.raises(ConfigError):
        LinkCalibration.from_mapping({k: v for k, v in LINK_FIELDS.items() if k != "split_hash"})
    with pytest.raises(ConfigError):
        LinkCalibration.from_mapping({**LINK_FIELDS, "t_link": float("nan")})
    with pytest.raises(ConfigError):
        LinkCalibration.from_mapping({**LINK_FIELDS, "evidence_level": "production"})
    parsed = LinkCalibration.from_mapping(LINK_FIELDS)
    assert parsed.t_link == 0.75


def test_calibrate_link_and_round_trip_file(tmp_path: Path) -> None:
    calibration = calibrate_link(
        [0.9, 0.85, 0.8, 0.7],
        [0.1, 0.2, 0.3, 0.6],
        target_false_link_rate=0.26,
        dataset_hash="celebA",
        split_hash="split-hash",
        model_version="test-embedder@1",
        evidence_level="development",
        calibrated_at=T0,
    )
    assert calibration["calibration_id"].startswith("link-")
    assert calibration["split"] == "validation"
    assert calibration["provenance"]["kind"] == "cross_source_link"
    assert "development value only" in calibration["provenance"]["note"]
    LinkCalibration.from_mapping(calibration)
    path = tmp_path / "link_calibration.json"
    write_link_calibration(path, calibration)
    loaded = load_link_calibration(path)
    assert loaded["t_link"] == calibration["t_link"]
    assert loaded["calibration_id"] == calibration["calibration_id"]
    cfg = apply_link_calibration(load_config(), path)
    assert cfg.matching.cross_source.t_link == calibration["t_link"]
    assert cfg.matching.cross_source.calibration_id == calibration["calibration_id"]
    assert cfg.matching.cross_source.evidence_level == "development"
    assert cfg.matching.gallery.threshold is None
    assert cfg.matching.gallery.calibration_id is None
    with pytest.raises(CalibrationError):
        calibrate_link(
            [0.9],
            [0.1],
            dataset_hash="celebA",
            model_version="stub-0.0.0",
        )
    with pytest.raises(CalibrationError):
        calibrate_link([0.9], [0.1], dataset_hash="celebA", evidence_level="production")
    with pytest.raises(CalibrationError):
        write_link_calibration(tmp_path / "bad.json", {"t_link": 0.5})
    (tmp_path / "bad.json").write_text('{"t_link": 0.5}', encoding="utf-8")
    with pytest.raises(CalibrationError):
        load_link_calibration(tmp_path / "bad.json")


def test_apply_calibration_accepts_separate_cross_source_block(tmp_path: Path) -> None:
    calibration = calibrate_link(
        [0.9, 0.8],
        [0.1, 0.2],
        target_false_link_rate=0.26,
        dataset_hash="celebA",
        split_hash="split-hash",
        model_version="test-embedder@1",
        calibrated_at=T0,
    )
    gallery = {
        "threshold": 0.8,
        "margin": 0.1,
        "calibration_id": "cal-1",
        "dataset_hash": "data-1",
    }
    nested = tmp_path / "calibration.json"
    nested.write_text(json.dumps({**gallery, "cross_source": calibration}), encoding="utf-8")
    cfg = apply_calibration(load_config(), nested)
    assert cfg.matching.gallery.threshold == 0.8
    assert cfg.matching.gallery.calibration_id == "cal-1"
    assert cfg.matching.cross_source.t_link == calibration["t_link"]
    assert cfg.matching.cross_source.calibration_id == calibration["calibration_id"]
    old_style = tmp_path / "old.json"
    old_style.write_text(json.dumps(gallery), encoding="utf-8")
    cfg2 = apply_calibration(load_config(), old_style)
    assert cfg2.matching.cross_source.t_link is None


def test_cross_source_linking_is_nontransitive_and_has_provenance() -> None:
    cfg = load_config()
    cfg.matching.cross_source = CrossSourceConfig(**LINK_FIELDS)
    pipeline = _make_pipeline(cfg)
    sources = [
        SourceSpec(ColorAdapter("cam-a", (255, 0, 0), T0), zone="entrance-A"),
        SourceSpec(
            ColorAdapter("cam-b", (204, 153, 0), T0 + timedelta(seconds=2)), zone="entrance-A"
        ),
        SourceSpec(
            ColorAdapter("cam-c", (0, 255, 0), T0 + timedelta(seconds=4)), zone="entrance-A"
        ),
    ]
    result = pipeline.run(sources)
    assert len(result.links) == 1
    link = result.links[0]
    assert link["source_id"] == "cam-b"
    assert link["track_id"] == "cam-b-t0002"
    assert link["linked_source_id"] == "cam-a"
    assert link["linked_track_id"] == "cam-a-t0001"
    assert link["score"] == pytest.approx(0.8, abs=1e-3)
    assert link["threshold"] == 0.75
    assert link["transitive"] is False
    assert link["calibration_id"] == "link-test-0001"
    assert link["dataset_hash"] == "celebA"
    assert link["model_version"] == "test-embedder@1"
    assert link["evidence_level"] == "development"
    assert 1.5 <= link["time_delta_s"] <= 2.5
    # cam-c has cosine 0.6 to cam-b (below t_link) and 0.0 to cam-a: no transitive link.
    assert all(item["source_id"] != "cam-c" for item in result.links)
    summary = summarize_link_events(
        result.links,
        [("cam-b", "cam-b-t0002", "cam-a", "cam-a-t0001")],
        window_s=30 * 60,
    )
    assert summary["true_links"] == 1
    assert summary["false_links"] == 0
    assert summary["missed_links"] == 0
    assert summary["non_transitive"] is True
    assert summary["within_time_window"] is True


def test_cross_source_linking_respects_time_window() -> None:
    cfg = load_config()
    cfg.matching.cross_source = CrossSourceConfig(**LINK_FIELDS)
    pipeline = _make_pipeline(cfg, window_minutes=0.01)  # 0.6 s window
    sources = [
        SourceSpec(ColorAdapter("cam-a", (255, 0, 0), T0), zone="entrance-A"),
        SourceSpec(
            ColorAdapter("cam-b", (204, 153, 0), T0 + timedelta(seconds=5)), zone="entrance-A"
        ),
    ]
    result = pipeline.run(sources)
    assert result.links == []


def test_cross_source_link_conflict_with_gallery_match_raises_an01() -> None:
    cfg = load_config()
    cfg.matching.cross_source = CrossSourceConfig(**LINK_FIELDS)
    gallery = InMemoryGallery()
    gallery.enroll(
        "alice",
        np.array([[1.0, 0.0, 0.0] + [0.0] * 125], dtype=np.float32),
        actor="test",
        model_version="test-embedder@1",
        consent_recorded=True,
    )
    gallery.enroll(
        "bob",
        np.array([[0.8, 0.6, 0.0] + [0.0] * 125], dtype=np.float32),
        actor="test",
        model_version="test-embedder@1",
        consent_recorded=True,
    )
    policy = PolicyConfig(
        threshold=0.9, margin=0.1, calibration_id="test-cal", dataset_hash="test-data"
    )
    pipeline = _make_pipeline(cfg, gallery=gallery, policy=policy)
    result = pipeline.run(
        [
            SourceSpec(ColorAdapter("cam-a", (255, 0, 0), T0), zone="entrance-A"),
            SourceSpec(
                ColorAdapter("cam-b", (204, 153, 0), T0 + timedelta(seconds=2)),
                zone="entrance-A",
            ),
        ]
    )
    assert [d.result.primary_outcome for d in result.decisions] == ["match", "match"]
    assert [d.identity_id for d in result.decisions] == ["alice", "bob"]
    assert len(result.links) == 1
    conflicts = [a for a in result.anomalies if a.rule_id == "AN-01"]
    assert conflicts
    assert conflicts[0].evidence["link_identity_id"] == "alice"
    assert "conflicts with gallery match" in conflicts[0].explanation
    assert "bob" in conflicts[0].explanation
