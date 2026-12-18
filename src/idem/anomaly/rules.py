"""Rule-based anomaly layer AN-01..AN-05 (docs/08_anomaly_rules.md).

An anomaly is a signal for human review, never proof of wrongdoing. It never
changes a primary outcome. Ordinary low-quality cases are excluded from AN-01,
AN-02 and AN-03. Stub outputs never raise an anomaly.
"""

from __future__ import annotations

import uuid
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from idem.common.config import AnomalyConfig, ZonesConfig
from idem.common.time import utcnow


@dataclass(frozen=True)
class DecisionEvent:
    observation_id: str
    source_id: str
    timestamp: datetime  # effective time (aware)
    identity_id: str | None
    outcome: str  # match | no_match | uncertain | insufficient_quality
    top_score: float | None = None
    quality_state: str = "usable"
    model_version: str = "stub-0.0.0"
    is_stub: bool = False
    zone: str | None = None
    frame_hash: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    ingested_at: datetime | None = None
    link_identity_id: str | None = None
    track_id: str | None = None


@dataclass
class AnomalyEvent:
    rule_id: str
    explanation: str
    observation_ids: list[str]
    source_ids: list[str]
    identity_ids: list[str]
    created_at: datetime
    scores: list[float] = field(default_factory=list)
    model_version: str | None = None
    threshold_used: float | None = None
    calibration_id: str | None = None
    review_status: str = "pending"
    is_anomaly_proof: bool = False
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    severity: str = "review"
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = self.__dict__.copy()
        data["created_at"] = self.created_at.isoformat()
        return data


class AnomalyEngine:
    def __init__(
        self,
        config: AnomalyConfig,
        zones: ZonesConfig,
        *,
        threshold: float | None = None,
        calibration_id: str | None = None,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self.config = config
        self.zones = zones
        self.threshold = threshold
        self.calibration_id = calibration_id
        self.clock = clock
        self._seen_observation_ids: set[str] = set()
        self._seen_frame_keys: set[tuple[str, str, tuple[float, float, float, float] | None]] = (
            set()
        )
        self._events: list[DecisionEvent] = []
        self._uncertain: dict[str, deque[datetime]] = defaultdict(deque)
        self._emitted_pairs: set[tuple[str, str, str]] = set()

    def _event(
        self, rule_id: str, explanation: str, events: list[DecisionEvent], **extra: Any
    ) -> AnomalyEvent:
        return AnomalyEvent(
            rule_id=rule_id,
            explanation=explanation,
            observation_ids=[e.observation_id for e in events],
            source_ids=sorted({e.source_id for e in events}),
            identity_ids=sorted({e.identity_id for e in events if e.identity_id}),
            created_at=self.clock(),
            scores=[e.top_score for e in events if e.top_score is not None],
            model_version=events[0].model_version if events else None,
            threshold_used=self.threshold,
            calibration_id=self.calibration_id,
            severity="high" if rule_id == "AN-01" else "review",
            evidence=extra,
        )

    def process(self, event: DecisionEvent) -> list[AnomalyEvent]:
        anomalies: list[AnomalyEvent] = []

        # Exclusion gate step 1: stub or placeholder outcomes never raise anomalies.
        if event.is_stub or event.model_version.startswith("stub-"):
            return anomalies

        # AN-05: duplicate observation ID or identical frame_hash + bbox from same source.
        frame_key = (event.source_id, event.frame_hash or "", event.bbox)
        is_duplicate = event.observation_id in self._seen_observation_ids or (
            event.frame_hash is not None and frame_key in self._seen_frame_keys
        )
        if is_duplicate and self.config.r5.enabled:
            anomalies.append(
                self._event(
                    "AN-05",
                    (
                        f"Duplicate observation from {event.source_id}: "
                        f"{event.observation_id} repeats an earlier observation ID or frame/bbox."
                    ),
                    [event],
                    duplicate_type="observation_id_or_frame_bbox",
                )
            )
        self._seen_observation_ids.add(event.observation_id)
        if event.frame_hash is not None:
            self._seen_frame_keys.add(frame_key)
        if is_duplicate:
            return anomalies

        # AN-04 source health (clock skew / heartbeat gap).
        if self.config.r4.enabled and event.ingested_at is not None:
            skew = abs((event.ingested_at - event.timestamp).total_seconds())
            if skew > self.config.r4.max_clock_skew_s:
                anomalies.append(
                    self._event(
                        "AN-04",
                        (
                            f"Source {event.source_id} clock skew of {skew:.1f}s exceeds "
                            f"{self.config.r4.max_clock_skew_s:.0f}s tolerance."
                        ),
                        [event],
                        skew_seconds=skew,
                    )
                )
        # Note: heartbeat gaps are a live source-health signal handled by
        # SourceHealthMonitor, so sparse recorded events do not raise AN-04.

        # Exclusion gate step 2: ordinary low-quality / insufficient observations.
        quality_ok = event.quality_state == "usable"
        if quality_ok and event.outcome == "uncertain":
            queue = self._uncertain[event.source_id]
            queue.append(event.timestamp)
            window = timedelta(minutes=self.config.r3.window_minutes)
            while queue and event.timestamp - queue[0] > window:
                queue.popleft()
            if len(queue) >= self.config.r3.count:
                recent = list(queue)[-self.config.r3.count :]
                anomalies.append(
                    self._event(
                        "AN-03",
                        (
                            f"{len(recent)} uncertain outcomes from {event.source_id} within "
                            f"{self.config.r3.window_minutes:.0f} minutes while quality passes."
                        ),
                        [event],
                        count=len(recent),
                        window_minutes=self.config.r3.window_minutes,
                    )
                )
                self._uncertain[event.source_id].clear()

        if quality_ok and event.outcome == "match" and event.identity_id:
            # Cross-source link conflicts with a gallery match (AN-01 extension).
            if event.link_identity_id and event.link_identity_id != event.identity_id:
                anomalies.append(
                    self._event(
                        "AN-01",
                        (
                            f"Cross-source link ({event.link_identity_id}) conflicts with "
                            f"gallery match ({event.identity_id}) for {event.observation_id}."
                        ),
                        [event],
                        link_identity_id=event.link_identity_id,
                    )
                )
            for prev in self._events:
                if prev.identity_id != event.identity_id or prev.source_id == event.source_id:
                    continue
                if prev.outcome != "match" or prev.quality_state != "usable":
                    continue
                pair_key = (
                    event.identity_id,
                    min(prev.observation_id, event.observation_id),
                    max(prev.observation_id, event.observation_id),
                )
                if pair_key in self._emitted_pairs:
                    continue
                elapsed = abs((event.timestamp - prev.timestamp).total_seconds())
                travel = self.zones.min_travel_time(prev.zone, event.zone)
                if elapsed >= travel:
                    continue
                if elapsed <= self.config.r1.conflict_window_s:
                    self._emitted_pairs.add(pair_key)
                    anomalies.append(
                        self._event(
                            "AN-01",
                            (
                                f"Same identity ({event.identity_id}) matched at "
                                f"{prev.source_id} and {event.source_id} within "
                                f"{elapsed:.1f}s; minimum travel time between zones is "
                                f"{travel:.0f}s."
                            ),
                            [prev, event],
                            elapsed_s=elapsed,
                            min_travel_time_s=travel,
                        )
                    )
                else:
                    self._emitted_pairs.add(pair_key)
                    anomalies.append(
                        self._event(
                            "AN-02",
                            (
                                f"Implausible transition for {event.identity_id}: "
                                f"{prev.source_id} to {event.source_id} in {elapsed:.1f}s; "
                                f"minimum travel time is {travel:.0f}s."
                            ),
                            [prev, event],
                            elapsed_s=elapsed,
                            min_travel_time_s=travel,
                        )
                    )

        self._events.append(event)
        return anomalies

    def history(self) -> list[DecisionEvent]:
        return list(self._events)
