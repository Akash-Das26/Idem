"""Observation record model (schema 0.1.1) and schema validation helpers.

Pydantic model mirrors schemas/observation.schema.json. validate_record() runs
the JSON Schema with a format checker so date-time format assertions are active.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator, FormatChecker
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = ROOT / "schemas" / "observation.schema.json"
SCHEMA_VERSION: Literal["0.1.1"] = "0.1.1"
ID_PATTERN = r"^[A-Za-z0-9._:-]+$"


def _check_tz(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware (RFC 3339 offset required)")
    return value


class FaceBBox(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)


class Pose(BaseModel):
    model_config = ConfigDict(extra="forbid")
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None


class Quality(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: Literal["usable", "low_quality", "insufficient"]
    score: float = Field(ge=0.0, le=1.0)
    face_size_px: tuple[float, float] | None = None
    blur_score: float | None = Field(default=None, ge=0.0, le=1.0)
    occlusion_score: float | None = Field(default=None, ge=0.0, le=1.0)
    pose: Pose | None = None
    issues: list[
        Literal[
            "too_small", "blurry", "occluded", "extreme_pose", "low_light", "partial_face", "other"
        ]
    ] = Field(default_factory=list)


class LocationContext(BaseModel):
    model_config = ConfigDict(extra="forbid")
    zone: str | None = Field(default=None, max_length=128)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    approximate_position: str | None = Field(default=None, max_length=128)
    heading_deg: float | None = Field(default=None, ge=0, lt=360)


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    adapter: str | None = Field(default=None, min_length=1, max_length=128)
    is_stub: bool = False
    data_origin: Literal[
        "development", "consented_test", "target_pilot", "operational", "unknown"
    ] = "unknown"


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["0.1.1"] = SCHEMA_VERSION
    observation_id: str = Field(min_length=1, max_length=128, pattern=ID_PATTERN)
    source_id: str = Field(min_length=1, max_length=128, pattern=ID_PATTERN)
    source_type: Literal["camera", "drone", "file", "unknown"]
    timestamp: datetime
    source_clock_offset_s: float = 0.0
    ingested_at: datetime | None = None
    frame_ref: str | None = Field(default=None, max_length=512)
    face_crop_ref: str | None = Field(default=None, max_length=512)
    face_bbox: FaceBBox | None = None
    quality: Quality
    model_version: str = Field(min_length=1, max_length=128)
    model_versions: dict[str, str] | None = None
    location_context: LocationContext | None = None
    provenance: Provenance

    @field_validator("timestamp", "ingested_at")
    @classmethod
    def _tz_aware(cls, value: datetime | None) -> datetime | None:
        return _check_tz(value) if value is not None else None

    @model_validator(mode="after")
    def _stub_consistency(self) -> Observation:
        is_stub_version = self.model_version.startswith("stub-")
        if self.provenance.is_stub != is_stub_version:
            raise ValueError(
                "provenance.is_stub must be true if and only if model_version starts with 'stub-'"
            )
        return self

    def effective_time(self) -> datetime:
        """Capture time corrected by source_clock_offset_s (D-07)."""
        return self.timestamp.astimezone(UTC) + timedelta(seconds=self.source_clock_offset_s)

    def to_record(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


_VALIDATOR: Draft202012Validator | None = None


def _schema_validator() -> Draft202012Validator:
    global _VALIDATOR
    if _VALIDATOR is None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        _VALIDATOR = Draft202012Validator(schema, format_checker=FormatChecker())
    return _VALIDATOR


def validate_record(record: dict[str, Any]) -> list[str]:
    """Return JSON Schema validation error messages for one record (empty = valid)."""
    return [error.message for error in _schema_validator().iter_errors(record)]


def observation_to_record(observation: Observation) -> dict[str, Any]:
    """Serialize and verify against the JSON Schema; raise ValueError on mismatch."""
    record = observation.model_dump(mode="json", exclude_none=True)
    errors = validate_record(record)
    if errors:
        raise ValueError(f"observation record failed JSON Schema: {errors[:3]}")
    return record
