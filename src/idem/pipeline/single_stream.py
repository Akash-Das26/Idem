"""Single-stream / multi-source pipeline orchestration.

Flow per frame: sampler dedupe -> detector -> quality gate -> align -> embed ->
per-source IoU tracker (quality-weighted aggregation) -> gallery search ->
decision policy -> anomaly layer. Provenance travels with every observation.
A failing source does not stop other sources.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from idem.alignment.align import align_face
from idem.anomaly.rules import AnomalyEngine, AnomalyEvent, DecisionEvent
from idem.common.config import AppConfig, ZonesConfig
from idem.common.decision import DecisionResult, PolicyConfig, UncalibratedPolicy
from idem.common.observation import FaceBBox, Observation, Quality, observation_to_record
from idem.common.time import utcnow
from idem.common.types import FaceDetection, Frame, SourceHealth
from idem.decision.policy import decide
from idem.detection_quality.base import (
    Detector,
    QualityGate,
    QualityProfile,
    QualityResult,
)
from idem.embedding.base import Embedder
from idem.gallery.memory import InMemoryGallery, RecentEntry, RecentObservationStore
from idem.ingestion.base import InputAdapter
from idem.ingestion.file_adapter import cpu_percent_sample
from idem.matching.matcher import cosine_similarity
from idem.pipeline.tracking import IouTracker, Track
from idem.storage.sqlite_store import SqliteStore


@dataclass(frozen=True)
class SourceSpec:
    adapter: InputAdapter
    zone: str | None = None
    profile: str = "camera"
    data_origin: str = "development"


@dataclass
class PipelineDecision:
    decision_id: str
    source_id: str
    track_id: str | None
    observation_id: str
    result: DecisionResult
    created_at: datetime
    identity_id: str | None
    quality_state: str
    model_version: str
    is_stub: bool

    def to_record(self) -> dict[str, Any]:
        r = self.result
        return {
            "decision_id": self.decision_id,
            "observation_id": self.observation_id,
            "track_id": self.track_id,
            "source_id": self.source_id,
            "primary_outcome": r.primary_outcome,
            "reason_code": r.reason_code,
            "candidate_identity_id": r.candidate_identity_id,
            "top_score": r.top_score,
            "second_score": r.second_score,
            "margin_observed": r.margin_observed,
            "threshold_used": r.threshold_used,
            "margin_used": r.margin_used,
            "threshold_version": r.calibration_id,
            "model_version": r.model_version or self.model_version,
            "quality_state": self.quality_state,
            "quality_warning": r.quality_warning,
            "review_required": r.review_required,
            "anomaly_event_ids": r.anomaly_event_ids,
            "created_at": self.created_at.isoformat(),
            "is_stub": self.is_stub,
        }


@dataclass
class PipelineResult:
    observations: list[Observation] = field(default_factory=list)
    decisions: list[PipelineDecision] = field(default_factory=list)
    anomalies: list[AnomalyEvent] = field(default_factory=list)
    health: list[SourceHealth] = field(default_factory=list)
    links: list[dict[str, Any]] = field(default_factory=list)
    tracks: list[dict[str, Any]] = field(default_factory=list)
    frames_processed: int = 0
    frames_skipped_duplicate: int = 0
    frames_dropped_backpressure: int = 0
    faces_detected: int = 0
    quality_rejected: int = 0
    use_stub: bool = False

    def to_report(self) -> dict[str, Any]:
        return {
            "not_evidence": self.use_stub,
            "evidence_label": "not evidence (stub models)" if self.use_stub else "measured run",
            "counts": {
                "frames_processed": self.frames_processed,
                "frames_skipped_duplicate": self.frames_skipped_duplicate,
                "frames_dropped_backpressure": self.frames_dropped_backpressure,
                "faces_detected": self.faces_detected,
                "quality_rejected": self.quality_rejected,
                "observations": len(self.observations),
                "decisions": len(self.decisions),
                "anomalies": len(self.anomalies),
                "links": len(self.links),
            },
            "decisions": [d.to_record() for d in self.decisions],
            "anomalies": [a.to_dict() for a in self.anomalies],
            "links": self.links,
            "tracks": self.tracks,
            "health": [h.as_dict() for h in self.health],
        }


class SingleStreamPipeline:
    def __init__(
        self,
        cfg: AppConfig,
        detector: Detector,
        quality_gate: QualityGate,
        embedder: Embedder,
        gallery: InMemoryGallery,
        policy: PolicyConfig | UncalibratedPolicy,
        *,
        zones: ZonesConfig | None = None,
        anomaly_engine: AnomalyEngine | None = None,
        recent_store: RecentObservationStore | None = None,
        store: SqliteStore | None = None,
        clock: Callable[[], datetime] = utcnow,
        id_factory: Callable[[], str] | None = None,
        adaptive_sampling: bool = False,
    ) -> None:
        self.cfg = cfg
        self.detector = detector
        self.quality_gate = quality_gate
        self.embedder = embedder
        self.gallery = gallery
        self.policy = policy
        self.zones = zones
        self.anomaly_engine = anomaly_engine
        self.recent_store = recent_store
        self.store = store
        self.clock = clock
        self.id_factory = id_factory or (lambda: str(uuid.uuid4()))
        self.adaptive_sampling = adaptive_sampling
        self.tracker = IouTracker(
            iou_min=cfg.tracking.iou_min,
            max_age_frames=cfg.tracking.max_age_frames,
            min_hits=cfg.tracking.min_hits,
            best_n=cfg.tracking.best_n,
            emit_every_k=cfg.tracking.emit_every_k,
        )
        self._profiles: dict[str, QualityProfile] = {}
        for name, p in cfg.quality.profiles.items():
            self._profiles[name] = QualityProfile(
                name=name,
                min_face_px=p.min_face_px,
                max_yaw=p.max_yaw,
                max_pitch=p.max_pitch,
                blur_floor=p.blur_floor,
                min_score=p.min_score,
                low_quality_floor=p.low_quality_floor,
                min_det_conf=p.min_det_conf,
            )
        self._is_stub = detector.version.startswith("stub-") or embedder.version.startswith("stub-")
        if self._is_stub:
            self.model_version = "stub-0.0.0"
        else:
            self.model_version = f"{detector.version}+{embedder.version}"
        self.model_versions = {
            "detector": detector.version,
            "quality_gate": quality_gate.version,
            "normalizer": "align-112@0.1.0",
            "embedder": embedder.version,
        }
        self._seq = 0
        self.links: list[dict[str, Any]] = []

    # -------------------------------------------------------------- helpers
    def _profile(self, name: str) -> QualityProfile:
        if name not in self._profiles:
            raise KeyError(f"unknown quality profile: {name}")
        return self._profiles[name]

    def _new_observation_id(self) -> str:
        self._seq += 1
        ident = self.id_factory()
        if not ident or not ident.replace("-", "").replace("_", "").isalnum():
            return f"obs-{self._seq:08d}"
        return ident

    def _quality_model(self, q: QualityResult) -> Quality:
        return Quality(
            state=q.state,  # type: ignore[arg-type]
            score=q.score,
            face_size_px=q.face_size_px,
            blur_score=q.blur_score,
            occlusion_score=q.occlusion_score,
            pose=q.pose,  # type: ignore[arg-type]
            issues=q.issues,  # type: ignore[arg-type]
        )

    def _build_observation(
        self,
        frame: Frame,
        det: FaceDetection,
        q: QualityResult,
        zone: str | None,
        data_origin: str,
    ) -> Observation:
        frame_ref = frame.metadata.get("frame_ref") if self.cfg.privacy.store_raw_frames else None
        provenance = {
            "adapter": str(frame.metadata.get("adapter", "adapter")),
            "is_stub": self._is_stub,
            "data_origin": data_origin,
        }
        location = {"zone": zone} if zone else None
        return Observation(
            observation_id=self._new_observation_id(),
            source_id=frame.source_id,
            source_type=frame.source_type,  # type: ignore[arg-type]
            timestamp=frame.timestamp,
            source_clock_offset_s=frame.source_clock_offset_s,
            ingested_at=self.clock(),
            frame_ref=frame_ref,
            face_crop_ref=None,
            face_bbox=FaceBBox(
                x=max(0.0, det.bbox[0]),
                y=max(0.0, det.bbox[1]),
                width=det.bbox[2],
                height=det.bbox[3],
            ),
            quality=self._quality_model(q),
            model_version=self.model_version,
            model_versions=self.model_versions,
            location_context=location,  # type: ignore[arg-type]
            provenance=provenance,  # type: ignore[arg-type]
        )

    # --------------------------------------------------------------- emit
    def _emit_track(
        self, track: Track, zone: str | None, frame_hash: str | None
    ) -> tuple[PipelineDecision, DecisionEvent] | None:
        aggregate = track.aggregate_embedding(self.cfg.tracking.best_n)
        if aggregate is None:
            return None
        self.tracker.mark_emitted(track)
        candidates = self.gallery.search(
            aggregate, self.cfg.matching.gallery.k, model_version=self.embedder.version
        )
        latest_obs_id = track.observation_ids()[-1]
        decision = decide(
            self.policy,
            latest_obs_id,
            track.last_quality_state,
            candidates,
            model_version=self.model_version,
        )
        decision_id = self.id_factory()
        created = self.clock()
        matched_identity = (
            decision.candidate_identity_id if decision.primary_outcome == "match" else None
        )
        pd = PipelineDecision(
            decision_id=decision_id,
            source_id=track.source_id,
            track_id=track.track_id,
            observation_id=latest_obs_id,
            result=decision,
            created_at=created,
            identity_id=matched_identity,
            quality_state=track.last_quality_state,
            model_version=self.model_version,
            is_stub=self._is_stub,
        )

        # Cross-source linking against recent observations from OTHER sources.
        link_identity: str | None = None
        track_time = self._track_time(track)
        if (
            self.recent_store is not None
            and self.cfg.matching.cross_source.t_link is not None
            and not self._is_stub
            and track_time is not None
        ):
            entries = self.recent_store.recent(
                track_time, exclude_source=track.source_id, model_version=self.embedder.version
            )
            best_entry: RecentEntry | None = None
            best_score = -2.0
            for entry in entries:
                try:
                    score = cosine_similarity(aggregate, entry.embedding)
                except ValueError:
                    continue
                if score > best_score:
                    best_score, best_entry = score, entry
            if best_entry is not None and best_score >= self.cfg.matching.cross_source.t_link:
                cross_source = self.cfg.matching.cross_source
                self.links.append(
                    {
                        "source_id": track.source_id,
                        "track_id": track.track_id,
                        "linked_source_id": best_entry.source_id,
                        "linked_track_id": best_entry.track_id,
                        "score": round(best_score, 6),
                        "threshold": cross_source.t_link,
                        "time_delta_s": round(
                            abs((track_time - best_entry.timestamp).total_seconds()), 3
                        ),
                        "transitive": False,
                        "calibration_id": cross_source.calibration_id,
                        "dataset_hash": cross_source.dataset_hash,
                        "model_version": self.embedder.version,
                        "evidence_level": cross_source.evidence_level,
                    }
                )
                link_identity = best_entry.identity_id

        event = DecisionEvent(
            observation_id=latest_obs_id,
            source_id=track.source_id,
            timestamp=track_time or created,
            identity_id=matched_identity,
            outcome=decision.primary_outcome,
            top_score=decision.top_score,
            quality_state=track.last_quality_state,
            model_version=self.model_version,
            is_stub=self._is_stub,
            zone=zone,
            frame_hash=frame_hash,
            bbox=track.bbox,
            ingested_at=created,
            link_identity_id=link_identity,
            track_id=track.track_id,
        )
        return pd, event

    def _track_time(self, track: Track) -> datetime | None:
        # Track timestamps come from the observation's effective time, recorded per track.
        return track.last_effective_time

    # ---------------------------------------------------------------- run
    def run(self, sources: list[SourceSpec]) -> PipelineResult:
        result = PipelineResult(use_stub=self._is_stub)
        observed_tracks: dict[str, dict[str, Any]] = {}
        self.links = []

        for spec in sources:
            profile = self._profile(spec.profile)
            tx = self._process_source(spec, profile, result, observed_tracks)
            result.health.append(tx)

        if self.store is not None:
            self._persist_tracks(result, observed_tracks)
        result.tracks = list(observed_tracks.values())
        result.links = self.links
        return result

    def _process_source(
        self,
        spec: SourceSpec,
        profile: QualityProfile,
        result: PipelineResult,
        observed_tracks: dict[str, dict[str, Any]],
    ) -> SourceHealth:
        adapter = spec.adapter
        source_id = adapter.source_id
        zone = spec.zone
        if self.store is not None:
            self.store.upsert_source(source_id, adapter.source_type, zone, spec.profile)
        last_hash: str | None = None
        skip_toggle = False
        frame_counter = 0
        source_duplicates = 0
        source_dropped = 0
        pending_effective: dict[str, datetime] = {}
        frame_hash_by_track: dict[str, str] = {}

        def emit(track: Track, ended: bool = False) -> None:
            if not self.tracker.should_emit(track, ending=ended):
                return
            emitted = self._emit_track(track, zone, frame_hash_by_track.get(track.track_id))
            if emitted is None:
                return
            pd, event = emitted
            if self.anomaly_engine is not None:
                anomalies = self.anomaly_engine.process(event)
                for anomaly in anomalies:
                    result.anomalies.append(anomaly)
                    pd.result.anomaly_event_ids.append(anomaly.event_id)
            result.decisions.append(pd)
            agg = track.aggregate_embedding(self.cfg.tracking.best_n)
            if agg is not None and self.recent_store is not None and not self._is_stub:
                qualities = [q for _, q, _ in track.embeddings]
                self.recent_store.add(
                    RecentEntry(
                        source_id=track.source_id,
                        track_id=track.track_id,
                        timestamp=pending_effective.get(track.track_id, pd.created_at),
                        embedding=agg,
                        quality_score=float(np.mean(qualities)) if qualities else 0.0,
                        model_version=self.embedder.version,
                        observation_ids=track.observation_ids(),
                        identity_id=pd.identity_id,
                    )
                )
                self.recent_store.purge(pending_effective.get(track.track_id, pd.created_at))
            observed_tracks[track.track_id] = {
                "track_id": track.track_id,
                "source_id": track.source_id,
                "hits": track.hits,
                "observation_ids": track.observation_ids(),
                "state": pd.result.primary_outcome,
                "reason_code": pd.result.reason_code,
                "candidate_identity_id": pd.result.candidate_identity_id,
                "top_score": pd.result.top_score,
                "model_version": self.model_version,
                "is_stub": self._is_stub,
            }

        try:
            for frame in adapter.frames():
                frame_counter += 1
                if self.adaptive_sampling and frame_counter % 20 == 0:
                    load = cpu_percent_sample()
                    if load > self.cfg.sampling.adaptive_cpu_high:
                        skip_toggle = True
                    elif load < self.cfg.sampling.adaptive_cpu_low:
                        skip_toggle = False
                if skip_toggle and frame_counter % 2 == 0:
                    result.frames_dropped_backpressure += 1
                    source_dropped += 1
                    continue
                if frame.frame_hash == last_hash:
                    result.frames_skipped_duplicate += 1
                    source_duplicates += 1
                    continue
                last_hash = frame.frame_hash
                result.frames_processed += 1

                detections = self.detector.detect(frame.image)[: self.cfg.detector.max_faces]
                result.faces_detected += len(detections)
                eligible: list[tuple[FaceDetection, QualityResult, Observation]] = []
                for det in detections:
                    q = self.quality_gate.assess(frame.image, det, profile)
                    obs = self._build_observation(frame, det, q, zone, spec.data_origin)
                    result.observations.append(obs)
                    if self.store is not None:
                        self.store.insert_observation(observation_to_record(obs))
                    if q.state == "insufficient":
                        result.quality_rejected += 1
                        decision = decide(
                            self.policy,
                            obs.observation_id,
                            "insufficient",
                            [],
                            model_version=self.model_version,
                        )
                        pd = PipelineDecision(
                            decision_id=self.id_factory(),
                            source_id=frame.source_id,
                            track_id=None,
                            observation_id=obs.observation_id,
                            result=decision,
                            created_at=self.clock(),
                            identity_id=None,
                            quality_state="insufficient",
                            model_version=self.model_version,
                            is_stub=self._is_stub,
                        )
                        result.decisions.append(pd)
                        if self.store is not None:
                            self.store.insert_decision(pd.to_record())
                        continue
                    eligible.append((det, q, obs))

                if not eligible:
                    continue
                associations = self.tracker.update(
                    source_id, frame.index, [item[0] for item in eligible]
                )
                for ended_track in self.tracker.pop_ended():
                    emit(ended_track, ended=True)
                for track, det_index in associations:
                    det, q, obs = eligible[det_index]
                    try:
                        crop = align_face(frame.image, det.landmarks)
                        embedding = self.embedder.embed(crop[None, ...])[0]
                    except (ValueError, np.linalg.LinAlgError):
                        result.quality_rejected += 1
                        continue
                    track.add_embedding(embedding, q.score, obs.observation_id)
                    track.last_quality_state = q.state
                    track.last_effective_time = obs.effective_time()
                    pending_effective[track.track_id] = obs.effective_time()
                    frame_hash_by_track[track.track_id] = frame.frame_hash
                    emit(track, ended=False)
        except Exception as exc:  # noqa: BLE001 - one failing source must not stop others
            # Emit pending tracks for the failed source before returning. Otherwise
            # they stay active and leak into the next source's tracking window.
            for ended_track in self.tracker.flush_all():
                try:
                    emit(ended_track, ended=True)
                except Exception:  # noqa: BLE001 - preserve the original source error
                    continue
            health = adapter.health()
            return SourceHealth(
                source_id=source_id,
                ok=False,
                frames_emitted=health.frames_emitted,
                dropped_frames=source_dropped,
                duplicates_skipped=source_duplicates,
                decode_errors=health.decode_errors,
                message=f"source error: {type(exc).__name__}: {exc}",
            )

        ended = self.tracker.flush_all()
        for track in ended:
            emit(track, ended=True)
        health = adapter.health()
        return SourceHealth(
            source_id=source_id,
            ok=health.ok,
            frames_emitted=health.frames_emitted,
            dropped_frames=source_dropped,
            duplicates_skipped=source_duplicates,
            decode_errors=health.decode_errors,
            message=health.message,
        )

    def _persist_tracks(
        self, result: PipelineResult, observed_tracks: dict[str, dict[str, Any]]
    ) -> None:
        if self.store is None:
            raise RuntimeError("store is required to persist tracks")
        for pd in result.decisions:
            self.store.insert_decision(pd.to_record())
        for anomaly in result.anomalies:
            self.store.insert_anomaly(anomaly.to_dict())
