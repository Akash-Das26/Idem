"""Skeleton checks only. No pipeline logic exists yet (Phase 3)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schemas" / "observation.schema.json"


def test_observation_schema_is_valid_json() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["properties"]["schema_version"]["const"] == "0.1.1"
    for field in (
        "source_id",
        "observation_id",
        "timestamp",
        "quality",
        "model_version",
        "provenance",
    ):
        assert field in schema["required"]


def test_packages_import() -> None:
    import idem
    from idem import (
        anomaly,
        common,
        dashboard_audit,
        detection_quality,
        embedding,
        gallery,
        ingestion,
        matching,
    )

    assert idem.__version__ == "0.0.0"
    assert all(mod is not None for mod in (anomaly, common, dashboard_audit, detection_quality))
    assert all(mod is not None for mod in (embedding, gallery, ingestion, matching))
