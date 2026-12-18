"""Security and privacy checks: no raw frames, no embeddings in logs/observations,
stub labelling, retention, and hash-chain tamper detection (also covered in storage tests)."""

from __future__ import annotations

import json
import logging

from idem.common.logging import JsonFormatter
from idem.common.observation import observation_to_record
from idem.ingestion.synthetic import SyntheticAdapter
from idem.pipeline.factory import build_pipeline
from idem.pipeline.single_stream import SourceSpec


def test_observations_store_no_raw_frame_or_embedding():
    pipeline = build_pipeline(backend="stub")
    result = pipeline.run([SourceSpec(SyntheticAdapter(n_frames=3), zone="z")])
    for obs in result.observations:
        record = observation_to_record(obs)
        assert record.get("frame_ref") is None
        assert record.get("face_crop_ref") is None
        text = json.dumps(record)
        assert "embedding" not in text.lower()
        assert "image" not in record


def test_logs_have_ids_and_no_embeddings():
    formatter = JsonFormatter()
    record = logging.LogRecord("idem", logging.INFO, __file__, 1, "decision", (), None)
    record.observation_id = "obs-1"
    record.track_id = "cam-01-t0001"
    payload = json.loads(formatter.format(record))
    assert payload["observation_id"] == "obs-1"
    assert "embedding" not in payload
    assert "image" not in payload


def test_stub_report_is_labelled_not_evidence():
    pipeline = build_pipeline(backend="stub")
    result = pipeline.run([SourceSpec(SyntheticAdapter(n_frames=3), zone="z")])
    report = result.to_report()
    assert report["not_evidence"] is True
    assert "not evidence" in report["evidence_label"]


def test_privacy_default_retention_config():
    from idem.common.config import load_config

    cfg = load_config()
    assert cfg.privacy.store_raw_frames is False
    assert cfg.privacy.store_face_crops is False
    assert cfg.matching.gallery.threshold is None  # uncalibrated by default
