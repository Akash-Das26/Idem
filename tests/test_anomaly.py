"""Anomaly rule tests AT-01..AT-10 and synthetic scenario scoring."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from idem.anomaly.health import SourceHealthMonitor
from idem.anomaly.rules import AnomalyEngine, DecisionEvent
from idem.common.config import AnomalyConfig, load_zones
from idem.evaluation.scenarios import generate_scenario, run_scenario

BASE = datetime(2026, 12, 18, 10, 0, 0, tzinfo=UTC)
ZONES = load_zones()


def engine() -> AnomalyEngine:
    return AnomalyEngine(AnomalyConfig(), ZONES)


def event(
    obs_id: str,
    source: str,
    zone: str,
    offset_s: float,
    identity: str | None,
    outcome: str = "match",
    *,
    quality: str = "usable",
    stub: bool = False,
    frame_hash: str | None = None,
    ingested_offset_s: float = 0.0,
) -> DecisionEvent:
    ts = BASE + timedelta(seconds=offset_s)
    return DecisionEvent(
        observation_id=obs_id,
        source_id=source,
        timestamp=ts,
        identity_id=identity,
        outcome=outcome,
        top_score=0.9,
        quality_state=quality,
        model_version="stub-0.0.0" if stub else "model-1.0.0",
        is_stub=stub,
        zone=zone,
        frame_hash=frame_hash or f"h-{obs_id}",
        bbox=(1.0, 1.0, 10.0, 10.0),
        ingested_at=ts + timedelta(seconds=ingested_offset_s),
    )


def test_at01_cross_source_conflict():
    eng = engine()
    assert eng.process(event("o1", "cam-03", "corridor-C", 0, "p1")) == []
    anomalies = eng.process(event("o2", "cam-04", "hall-D", 4, "p1"))
    assert [a.rule_id for a in anomalies] == ["AN-01"]
    assert anomalies[0].review_status == "pending"
    assert anomalies[0].is_anomaly_proof is False


def test_at02_insufficient_quality_excluded():
    eng = engine()
    eng.process(event("o1", "cam-03", "corridor-C", 0, "p1"))
    anomalies = eng.process(event("o2", "cam-04", "hall-D", 4, "p1", quality="insufficient"))
    assert anomalies == []


def test_at03_stub_never_raises_anomaly():
    eng = engine()
    assert eng.process(event("o1", "cam-03", "corridor-C", 0, "p1", stub=True)) == []
    assert eng.process(event("o2", "cam-04", "hall-D", 4, "p1", stub=True)) == []


def test_at04_implausible_transition():
    eng = engine()
    eng.process(event("o1", "cam-01", "entrance-A", 0, "p1"))
    anomalies = eng.process(event("o2", "cam-05", "doorway-E", 20, "p1"))
    assert [a.rule_id for a in anomalies] == ["AN-02"]


def test_at05_plausible_transition_no_anomaly():
    eng = engine()
    eng.process(event("o1", "cam-01", "entrance-A", 0, "p1"))
    assert eng.process(event("o2", "cam-05", "doorway-E", 120, "p1")) == []


def test_at06_single_uncertain_no_anomaly():
    eng = engine()
    assert eng.process(event("o1", "cam-01", "entrance-A", 0, None, "uncertain")) == []


def test_at07_repeated_uncertain():
    eng = engine()
    out = []
    for i in range(5):
        out.extend(eng.process(event(f"o{i}", "cam-01", "entrance-A", i * 5, None, "uncertain")))
    assert [a.rule_id for a in out] == ["AN-03"]


def test_at08_source_health_not_person_anomaly():
    monitor = SourceHealthMonitor(max_clock_skew_s=5, heartbeat_gap_s=10)
    assert monitor.record("cam-01", BASE) == []
    issues = monitor.record("cam-01", BASE + timedelta(seconds=30))
    assert "heartbeat_gap" in issues
    skew = monitor.record("cam-02", BASE, received_time=BASE + timedelta(seconds=8))
    assert "clock_skew" in skew


def test_at09_duplicate_observation_id():
    eng = engine()
    eng.process(event("o1", "cam-01", "entrance-A", 0, "p1"))
    anomalies = eng.process(event("o1", "cam-01", "entrance-A", 1, "p1"))
    assert [a.rule_id for a in anomalies] == ["AN-05"]


def test_at10_primary_outcome_unchanged():
    eng = engine()
    ev = event("o1", "cam-01", "entrance-A", 0, "p1")
    eng.process(ev)
    anomalies = eng.process(event("o2", "cam-04", "hall-D", 4, "p1"))
    assert anomalies and ev.outcome == "match"


def test_scenario_meets_anomaly_gates():
    scenario = generate_scenario(seed=0)
    result = run_scenario(scenario)
    metrics = result["metrics"]
    assert metrics["recall"] >= 0.90
    assert metrics["false_alert_rate"] <= 0.05
