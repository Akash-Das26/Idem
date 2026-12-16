"""Observation schema tests. Synthetic records only; no face images."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schemas" / "observation.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
VALIDATOR = Draft202012Validator(SCHEMA, format_checker=FormatChecker())


def valid_record() -> dict[str, Any]:
    return {
        "schema_version": "0.1.1",
        "observation_id": "obs-test-000001",
        "source_id": "file-camera-01",
        "source_type": "file",
        "timestamp": "2026-12-15T10:00:00+00:00",
        "ingested_at": "2026-12-15T10:00:01+00:00",
        "source_clock_offset_s": 0,
        "frame_ref": None,
        "face_crop_ref": None,
        "face_bbox": None,
        "quality": {
            "state": "usable",
            "score": 0.9,
            "face_size_px": [64, 64],
            "blur_score": None,
            "occlusion_score": None,
            "pose": None,
            "issues": [],
        },
        "model_version": "model-1.0.0",
        "model_versions": {"detector": "model-1.0.0", "embedder": "model-1.0.0"},
        "location_context": None,
        "provenance": {"adapter": "test-adapter", "is_stub": False, "data_origin": "development"},
    }


def is_valid(record: dict[str, Any]) -> bool:
    return VALIDATOR.is_valid(record)


def errors(record: dict[str, Any]) -> list[str]:
    return [error.message for error in VALIDATOR.iter_errors(record)]


def _set(path: tuple[str, ...], value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(record: dict[str, Any]) -> None:
        target: Any = record
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def _delete(*path: str) -> Callable[[dict[str, Any]], None]:
    def mutate(record: dict[str, Any]) -> None:
        target: Any = record
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return mutate


def _compose(*mutators: Callable[[dict[str, Any]], None]) -> Callable[[dict[str, Any]], None]:
    def mutate(record: dict[str, Any]) -> None:
        for mutator in mutators:
            mutator(record)

    return mutate


INVALID_CASES = [
    ("bad timestamp", _set(("timestamp",), "not-a-date")),
    ("naive timestamp without timezone", _set(("timestamp",), "2026-12-15T10:00:00")),
    ("naive ingested_at without timezone", _set(("ingested_at",), "2026-12-15T10:00:01")),
    (
        "stub model_version without provenance",
        _compose(_set(("model_version",), "stub-0.0.0"), _delete("provenance")),
    ),
    (
        "is_stub true with non-stub model_version",
        _compose(
            _set(("model_version",), "model-1.0.0"),
            _set(("provenance", "is_stub"), True),
        ),
    ),
    (
        "is_stub false with stub model_version",
        _compose(
            _set(("model_version",), "stub-0.0.0"),
            _set(("provenance", "is_stub"), False),
        ),
    ),
    ("unknown property", _set(("unexpected_field",), "x")),
    ("quality score above 1", _set(("quality", "score"), 1.5)),
    ("quality score below 0", _set(("quality", "score"), -0.1)),
    ("missing required field", _delete("source_id")),
    ("missing required observation_id", _delete("observation_id")),
    ("missing required quality", _delete("quality")),
    ("wrong schema_version", _set(("schema_version",), "0.1.0")),
]


@pytest.mark.parametrize(
    "mutate",
    [case[1] for case in INVALID_CASES],
    ids=[case[0] for case in INVALID_CASES],
)
def test_invalid_record_fails(mutate: Callable[[dict[str, Any]], None]) -> None:
    record = valid_record()
    mutate(record)
    assert not is_valid(record), errors(record)


def test_valid_record_passes() -> None:
    record = valid_record()
    assert is_valid(record), errors(record)


def test_valid_stub_record_passes() -> None:
    record = valid_record()
    record["model_version"] = "stub-0.0.0"
    record["provenance"]["is_stub"] = True
    assert is_valid(record), errors(record)


def test_format_checker_rejects_naive_timestamp() -> None:
    """Proves the format checker is active, not just type checking."""
    record = valid_record()
    record["timestamp"] = "2026-12-15T10:00:00"
    messages = errors(record)
    assert messages, "naive timestamp must fail format validation"
    assert any("date-time" in message or "timezone" in message.lower() for message in messages)
