"""Observation model and schema round-trip tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from idem.common.observation import Observation, observation_to_record, validate_record


def make_obs(**overrides):
    data = {
        "observation_id": "obs-1",
        "source_id": "cam-01",
        "source_type": "camera",
        "timestamp": datetime(2026, 12, 18, 10, 0, tzinfo=UTC),
        "ingested_at": datetime(2026, 12, 18, 10, 0, 1, tzinfo=UTC),
        "source_clock_offset_s": 2.0,
        "quality": {"state": "usable", "score": 0.9, "face_size_px": (64, 64), "issues": []},
        "model_version": "model-1.0.0",
        "model_versions": {"detector": "d", "embedder": "e"},
        "provenance": {"adapter": "test", "is_stub": False, "data_origin": "development"},
    }
    data.update(overrides)
    return Observation(**data)


def test_roundtrip_validates_against_schema():
    obs = make_obs()
    record = observation_to_record(obs)
    assert validate_record(record) == []
    assert record["schema_version"] == "0.1.1"


def test_effective_time_uses_offset():
    obs = make_obs()
    assert obs.effective_time() == obs.timestamp + timedelta(seconds=2.0)


def test_stub_consistency_enforced():
    with pytest.raises(ValidationError):
        make_obs(model_version="stub-0.0.0")
    with pytest.raises(ValidationError):
        make_obs(provenance={"adapter": "t", "is_stub": True, "data_origin": "development"})
    obs = make_obs(
        model_version="stub-0.0.0",
        provenance={"adapter": "t", "is_stub": True, "data_origin": "development"},
    )
    assert observation_to_record(obs)["provenance"]["is_stub"] is True


def test_naive_timestamp_rejected():
    with pytest.raises(ValidationError):
        make_obs(timestamp=datetime(2026, 12, 18, 10, 0))


def test_extra_field_rejected():
    with pytest.raises(ValidationError):
        make_obs(unexpected="x")
