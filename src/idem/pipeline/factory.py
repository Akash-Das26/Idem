"""Build pipeline components from config. Model selection is by config only."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from idem.anomaly.rules import AnomalyEngine
from idem.common.config import AppConfig, load_config, load_zones
from idem.common.decision import LinkCalibration, PolicyConfig, UncalibratedPolicy
from idem.common.errors import ConfigError
from idem.common.time import utcnow
from idem.decision.policy import build_policy
from idem.detection_quality.base import Detector, QualityGate
from idem.detection_quality.quality import HeuristicQualityGate
from idem.detection_quality.stub import StubDetector
from idem.detection_quality.yunet import YuNetDetector
from idem.embedding.base import Embedder
from idem.embedding.sface import SFaceEmbedder
from idem.embedding.stub import StubEmbedder
from idem.evaluation.calibration import load_link_calibration
from idem.gallery.memory import InMemoryGallery, RecentObservationStore
from idem.pipeline.single_stream import SingleStreamPipeline
from idem.storage.sqlite_store import SqliteStore


def _apply_link_mapping(cfg: AppConfig, mapping: dict[str, Any]) -> AppConfig:
    link = LinkCalibration.from_mapping(mapping)
    cfg.matching.cross_source.t_link = link.t_link
    cfg.matching.cross_source.calibration_id = link.calibration_id
    cfg.matching.cross_source.dataset_hash = link.dataset_hash
    cfg.matching.cross_source.split_hash = link.split_hash
    cfg.matching.cross_source.model_version = link.model_version
    cfg.matching.cross_source.evidence_level = link.evidence_level
    return cfg


def apply_link_calibration(cfg: AppConfig, path: str | Path) -> AppConfig:
    """Load a standalone linking calibration file into matching.cross_source."""
    return _apply_link_mapping(cfg, load_link_calibration(path))


def apply_calibration(cfg: AppConfig, path: str | Path) -> AppConfig:
    """Overlay gallery calibration, plus optional cross_source linking calibration.

    The gallery threshold and the linking threshold have separate provenance.
    Existing calibration files without a cross_source block leave linking unchanged.
    """
    data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError("calibration must be a JSON object", "config_invalid")
    policy = PolicyConfig.from_mapping(data)
    cfg.matching.gallery.threshold = policy.threshold
    cfg.matching.gallery.margin = policy.margin
    cfg.matching.gallery.calibration_id = policy.calibration_id
    cfg.matching.gallery.dataset_hash = policy.dataset_hash
    cfg.matching.gallery.low_quality_mode = policy.low_quality_mode
    if "cross_source" in data:
        cross = data["cross_source"]
        if not isinstance(cross, dict):
            raise ConfigError("cross_source calibration must be a mapping", "config_invalid")
        _apply_link_mapping(cfg, cross)
    return cfg


def build_detector(cfg: AppConfig, backend: str) -> Detector:
    if backend == "stub":
        return StubDetector()
    if backend == "onnx":
        model = cfg.resolve(cfg.paths.models_dir) / cfg.detector.model
        return YuNetDetector(
            model,
            input_size=cfg.detector.input_size,
            conf_min=cfg.detector.conf_min,
            nms_iou=cfg.detector.nms_iou,
            max_faces=cfg.detector.max_faces,
            ort_threads=cfg.runtime.ort_threads,
            version=cfg.detector.model_version,
        )
    raise ConfigError(f"unknown backend: {backend}", "config_invalid", "backend")


def build_embedder(cfg: AppConfig, backend: str) -> Embedder:
    if backend == "stub":
        return StubEmbedder(dim=cfg.embedder.dim)
    if backend == "onnx":
        model = cfg.resolve(cfg.paths.models_dir) / cfg.embedder.model
        return SFaceEmbedder(
            model,
            dim=cfg.embedder.dim,
            ort_threads=cfg.runtime.ort_threads,
            version=cfg.embedder.model_version,
        )
    raise ConfigError(f"unknown backend: {backend}", "config_invalid", "backend")


def build_quality_gate(cfg: AppConfig) -> QualityGate:
    return HeuristicQualityGate(
        weights=cfg.quality.weights.model_dump(),
        ideal_face_px=cfg.quality.ideal_face_px,
        blur_ref=cfg.quality.blur_ref,
        occlusion_floor=cfg.quality.occlusion_floor,
    )


def build_pipeline(
    cfg: AppConfig | None = None,
    *,
    backend: str = "stub",
    calibration_path: str | Path | None = None,
    link_calibration_path: str | Path | None = None,
    store: SqliteStore | None = None,
    adaptive_sampling: bool = False,
    clock: Callable[[], datetime] = utcnow,
) -> SingleStreamPipeline:
    cfg = cfg or load_config()
    if calibration_path is not None:
        cfg = apply_calibration(cfg, calibration_path)
    if link_calibration_path is not None:
        cfg = apply_link_calibration(cfg, link_calibration_path)
    zones = load_zones(cfg.resolve(cfg.anomaly.zones_file))
    policy: PolicyConfig | UncalibratedPolicy = build_policy(cfg.matching.gallery)
    threshold = policy.threshold if isinstance(policy, PolicyConfig) else None
    calibration_id = policy.calibration_id if isinstance(policy, PolicyConfig) else None
    engine = AnomalyEngine(
        cfg.anomaly, zones, threshold=threshold, calibration_id=calibration_id, clock=clock
    )
    gallery = InMemoryGallery()
    recent = RecentObservationStore(cfg.matching.cross_source.window_minutes)
    return SingleStreamPipeline(
        cfg,
        build_detector(cfg, backend),
        build_quality_gate(cfg),
        build_embedder(cfg, backend),
        gallery,
        policy,
        zones=zones,
        anomaly_engine=engine,
        recent_store=recent,
        store=store,
        clock=clock,
        adaptive_sampling=adaptive_sampling,
    )
