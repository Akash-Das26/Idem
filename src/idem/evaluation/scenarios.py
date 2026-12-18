"""Synthetic multi-source scenario generator with ground truth (docs/09 section 3).

Builds timelines for 6 virtual sources with normal sightings, ordinary low-quality
cases, duplicates, clock skew and injected true conflicts. Ground truth drives
automatic scoring of anomaly recall and false alerts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from idem.anomaly.rules import AnomalyEngine, DecisionEvent
from idem.common.config import AnomalyConfig, ZonesConfig, load_zones
from idem.evaluation.metrics import anomaly_metrics


@dataclass
class Scenario:
    name: str
    events: list[DecisionEvent]
    expected: list[dict[str, Any]] = field(default_factory=list)
    benign: list[dict[str, Any]] = field(default_factory=list)
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "events": [
                {
                    **e.__dict__,
                    "timestamp": e.timestamp.isoformat(),
                    "ingested_at": e.ingested_at.isoformat() if e.ingested_at else None,
                }
                for e in self.events
            ],
            "expected": self.expected,
            "benign": self.benign,
        }


def generate_scenario(seed: int = 0, zones: ZonesConfig | None = None) -> Scenario:
    zones = zones or load_zones()
    base = datetime(2026, 12, 18, 10, 0, 0, tzinfo=UTC)
    events: list[DecisionEvent] = []
    expected: list[dict[str, Any]] = []
    benign: list[dict[str, Any]] = []

    def add(
        obs_id: str,
        source: str,
        zone: str,
        offset_s: float,
        identity: str | None,
        outcome: str,
        *,
        quality: str = "usable",
        score: float | None = 0.9,
        ingested_offset_s: float = 0.0,
        frame_hash: str | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        model_version: str = "yunet-2023mar@8f2383e4+sface-2021dec@0ba9fbfa",
    ) -> DecisionEvent:
        ts = base + timedelta(seconds=offset_s)
        event = DecisionEvent(
            observation_id=obs_id,
            source_id=source,
            timestamp=ts,
            identity_id=identity,
            outcome=outcome,
            top_score=score,
            quality_state=quality,
            model_version=model_version,
            is_stub=False,
            zone=zone,
            frame_hash=frame_hash or f"hash-{obs_id}",
            bbox=bbox or (10.0, 10.0, 80.0, 80.0),
            ingested_at=ts + timedelta(seconds=ingested_offset_s),
        )
        events.append(event)
        return event

    # Normal consistent sightings: travel time 20s, elapsed 25s -> benign.
    add("obs-normal-1", "cam-01", "entrance-A", 0, "person-1", "match")
    add("obs-normal-2", "cam-02", "corridor-B", 25, "person-1", "match")
    benign.extend(
        [
            {"observation_ids": ["obs-normal-1"], "case": "normal_sighting"},
            {"observation_ids": ["obs-normal-2"], "case": "normal_sighting"},
        ]
    )

    # Ordinary low-quality cases: never anomalies.
    add(
        "obs-lowq-1",
        "cam-05",
        "doorway-E",
        30,
        None,
        "insufficient_quality",
        quality="insufficient",
        score=0.1,
    )
    add(
        "obs-lowq-2", "cam-05", "doorway-E", 31, None, "uncertain", quality="low_quality", score=0.5
    )
    benign.extend(
        [
            {"observation_ids": ["obs-lowq-1"], "case": "insufficient_quality"},
            {"observation_ids": ["obs-lowq-2"], "case": "low_quality"},
        ]
    )

    # Injected AN-01: same identity at two non-traversable zones 4s apart.
    add("obs-conflict-1", "cam-03", "corridor-C", 100, "person-2", "match")
    add("obs-conflict-2", "cam-04", "hall-D", 104, "person-2", "match")
    expected.append({"rule_id": "AN-01", "observation_ids": ["obs-conflict-1", "obs-conflict-2"]})

    # Injected AN-02: implausible transition (20s elapsed, 60s minimum travel).
    add("obs-transition-1", "cam-01", "entrance-A", 200, "person-3", "match")
    add("obs-transition-2", "cam-05", "doorway-E", 220, "person-3", "match")
    expected.append(
        {"rule_id": "AN-02", "observation_ids": ["obs-transition-1", "obs-transition-2"]}
    )

    # Injected AN-03: 5 uncertain outcomes from one source within 10 minutes.
    for i in range(5):
        add(f"obs-uncertain-{i}", "cam-06", "exit-F", 300 + i * 5, None, "uncertain", score=0.7)
    expected.append(
        {"rule_id": "AN-03", "observation_ids": [f"obs-uncertain-{i}" for i in range(5)]}
    )

    # Injected AN-04: clock skew of 8s on one event.
    add("obs-skew-1", "cam-02", "corridor-B", 400, "person-4", "match", ingested_offset_s=8.0)
    expected.append({"rule_id": "AN-04", "observation_ids": ["obs-skew-1"]})

    # Injected AN-05: duplicate observation ID from the same source.
    add("obs-normal-1", "cam-01", "entrance-A", 405, "person-1", "match")
    expected.append({"rule_id": "AN-05", "observation_ids": ["obs-normal-1"]})

    return Scenario(
        name="synthetic-multi-source-v1",
        events=events,
        expected=expected,
        benign=benign,
        seed=seed,
    )


def run_scenario(
    scenario: Scenario,
    config: AnomalyConfig | None = None,
    zones: ZonesConfig | None = None,
) -> dict[str, Any]:
    cfg = config or AnomalyConfig()
    zones = zones or load_zones()
    engine = AnomalyEngine(cfg, zones)
    predicted: list[dict[str, Any]] = []
    for event in scenario.events:
        for anomaly in engine.process(event):
            predicted.append(anomaly.to_dict())
    metrics = anomaly_metrics(predicted, scenario.expected)
    return {
        "scenario": scenario.name,
        "seed": scenario.seed,
        "metrics": metrics,
        "predicted": predicted,
        "expected": scenario.expected,
        "benign": scenario.benign,
    }
