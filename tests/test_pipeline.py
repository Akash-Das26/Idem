"""Pipeline integration tests: stub single stream, calibrated match, multi-source, ONNX smoke."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from idem.common.config import load_config
from idem.common.decision import PolicyConfig
from idem.common.observation import observation_to_record, validate_record
from idem.common.types import Frame, SourceHealth
from idem.ingestion.base import frame_hash
from idem.ingestion.synthetic import SyntheticAdapter, synthetic_image
from idem.pipeline.enrollment import embed_frame, enroll_from_folder
from idem.pipeline.factory import build_pipeline
from idem.pipeline.single_stream import SourceSpec

ROOT = Path(__file__).resolve().parents[1]


def calibrated_policy() -> PolicyConfig:
    return PolicyConfig(
        threshold=0.9, margin=0.1, calibration_id="test-cal", dataset_hash="test-data"
    )


def test_single_stream_stub_uncalibrated():
    pipeline = build_pipeline(backend="stub")
    result = pipeline.run([SourceSpec(SyntheticAdapter(n_frames=4), zone="test-zone")])
    assert result.use_stub is True
    assert result.observations
    assert result.decisions
    assert all(d.result.primary_outcome != "match" for d in result.decisions)
    report = result.to_report()
    assert report["not_evidence"] is True
    for obs in result.observations:
        record = observation_to_record(obs)
        assert validate_record(record) == []
        assert obs.provenance.is_stub is True
        assert obs.model_version.startswith("stub-")
        assert obs.frame_ref is None
        assert obs.face_crop_ref is None
        assert obs.quality.state in ("usable", "low_quality", "insufficient")


def test_stub_decisions_do_not_retain_recent_observation_entries():
    pipeline = build_pipeline(backend="stub")
    assert pipeline.recent_store is not None
    result = pipeline.run([SourceSpec(SyntheticAdapter(n_frames=6), zone="test-zone")])
    assert result.decisions
    assert len(pipeline.recent_store) == 0


def test_calibrated_pipeline_emits_match_with_margin():
    cfg = load_config()
    pipeline = build_pipeline(cfg, backend="stub")
    pipeline.policy = calibrated_policy()
    alice = embed_frame(pipeline, synthetic_image(seed=1))
    bob = embed_frame(pipeline, synthetic_image(seed=2))
    pipeline.gallery.enroll(
        "alice",
        np.stack(alice),
        actor="test",
        model_version="stub-0.0.0",
        consent_recorded=True,
    )
    pipeline.gallery.enroll(
        "bob",
        np.stack(bob),
        actor="test",
        model_version="stub-0.0.0",
        consent_recorded=True,
    )
    result = pipeline.run([SourceSpec(SyntheticAdapter(seed=1, n_frames=4), zone="test-zone")])
    assert result.decisions
    final = result.decisions[-1].result
    assert final.primary_outcome == "match"
    assert final.candidate_identity_id == "alice"
    assert final.reason_code == "clears_threshold_and_margin"


def test_no_match_decision_does_not_claim_candidate_as_identity():
    pipeline = build_pipeline(backend="stub")
    pipeline.policy = PolicyConfig(
        threshold=0.9, margin=0.1, calibration_id="test-cal", dataset_hash="test-data"
    )
    for label, seed in (("alice", 1), ("bob", 2)):
        vectors = embed_frame(pipeline, synthetic_image(seed=seed))
        pipeline.gallery.enroll(
            label,
            np.stack(vectors),
            actor="test",
            model_version="stub-0.0.0",
            consent_recorded=True,
        )
    result = pipeline.run([SourceSpec(SyntheticAdapter(seed=3, n_frames=4), zone="test-zone")])
    decision = result.decisions[-1]
    assert decision.result.primary_outcome == "no_match"
    assert decision.result.candidate_identity_id in ("alice", "bob")
    assert decision.identity_id is None


def test_multi_source_six_sources():
    pipeline = build_pipeline(backend="stub")
    specs = [
        SourceSpec(
            SyntheticAdapter(source_id=f"cam-{i:02d}", seed=i, n_frames=6),
            zone=f"zone-{i}",
            profile="camera",
        )
        for i in range(1, 7)
    ]
    result = pipeline.run(specs)
    assert len(result.health) == 6
    assert all(h.ok for h in result.health)
    assert len({o.source_id for o in result.observations}) == 6
    assert len(result.decisions) >= 6


class TinyAdapter:
    source_id = "tiny-01"
    source_type = "camera"

    def frames(self) -> Iterator[Frame]:
        from datetime import UTC, datetime

        image = np.full((40, 40, 3), 120, dtype=np.uint8)
        ts = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)
        yield Frame(
            source_id=self.source_id,
            source_type="camera",
            timestamp=ts,
            effective_time=ts,
            frame_hash=frame_hash(image),
            image=image,
            index=0,
            metadata={"adapter": "tiny", "zone": "test"},
        )

    def health(self) -> SourceHealth:
        return SourceHealth(source_id=self.source_id, ok=True, frames_emitted=1)


def test_insufficient_quality_never_matches():
    pipeline = build_pipeline(backend="stub")
    pipeline.policy = calibrated_policy()
    result = pipeline.run([SourceSpec(TinyAdapter(), zone="test")])
    assert result.quality_rejected >= 1
    assert result.decisions
    assert result.decisions[0].result.primary_outcome == "insufficient_quality"
    assert result.decisions[0].result.reason_code == "low_quality_input"


def test_enroll_from_folder_checks_consent_before_reading(tmp_path):
    pipeline = build_pipeline(backend="stub")
    folder = tmp_path / "gallery"
    (folder / "person-1").mkdir(parents=True)
    with pytest.raises(PermissionError):
        enroll_from_folder(
            pipeline, folder, actor="tester", consent_recorded=False, profile_name="camera"
        )


def test_schema_validation_on_observation_record():
    pipeline = build_pipeline(backend="stub")
    result = pipeline.run([SourceSpec(SyntheticAdapter(n_frames=2), zone="test-zone")])
    record = observation_to_record(result.observations[0])
    assert validate_record(record) == []
    assert "embedding" not in record


@pytest.mark.skipif(
    not (ROOT / "models" / "face_detection_yunet_2023mar.onnx").exists()
    or not (ROOT / "models" / "face_recognition_sface_2021dec.onnx").exists(),
    reason="ONNX models not fetched (run scripts/fetch_models.py)",
)
def test_onnx_models_load_and_run():
    cfg = load_config()
    pipeline = build_pipeline(cfg, backend="onnx")
    image = synthetic_image(seed=1)
    detections = pipeline.detector.detect(image)
    assert isinstance(detections, list)
    embeddings = pipeline.embedder.embed(np.zeros((112, 112, 3), dtype=np.uint8)[None, ...])
    assert embeddings.shape == (1, 128)
    assert np.isclose(np.linalg.norm(embeddings[0]), 1.0, atol=1e-4)
    assert pipeline.detector.version == cfg.detector.model_version
    assert pipeline.embedder.version == cfg.embedder.model_version
