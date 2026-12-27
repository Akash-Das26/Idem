"""Configuration loader and typed config models.

Config over constants: every tunable value comes from YAML. The defaults file is
configs/default.yaml. thresholds are null until calibration; the pipeline treats
null as uncalibrated and never emits MATCH.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from idem.common.decision import LINK_EVIDENCE_LEVELS

ROOT = Path(__file__).resolve().parents[3]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Base):
    models_dir: str = "models"
    db_path: str = "data/idem.sqlite3"


class SamplingConfig(_Base):
    fps: float = 4.0
    min_fps: float = 2.0
    queue_depth: int = 8
    adaptive_cpu_high: float = 85.0
    adaptive_cpu_low: float = 60.0
    duplicate_hash_size: int = 32


class DetectorConfig(_Base):
    name: str = "yunet"
    model: str = "face_detection_yunet_2023mar.onnx"
    input_size: tuple[int, int] = (640, 640)
    conf_min: float = 0.6
    nms_iou: float = 0.3
    max_faces: int = 10
    model_version: str = "yunet-2023mar@8f2383e4"


class QualityWeights(_Base):
    size: float = 0.30
    blur: float = 0.30
    pose: float = 0.20
    occlusion: float = 0.10
    det_conf: float = 0.10


class QualityProfileConfig(_Base):
    min_face_px: float = 40.0
    max_yaw: float = 45.0
    max_pitch: float = 30.0
    blur_floor: float = 20.0
    min_score: float = 0.45
    low_quality_floor: float = 0.60
    min_det_conf: float = 0.5


class QualityConfig(_Base):
    weights: QualityWeights = QualityWeights()
    ideal_face_px: float = 112.0
    blur_ref: float = 100.0
    occlusion_floor: float = 0.6
    profiles: dict[str, QualityProfileConfig] = Field(
        default_factory=lambda: {
            "camera": QualityProfileConfig(),
            "drone": QualityProfileConfig(
                min_face_px=56.0,
                max_yaw=35.0,
                max_pitch=25.0,
                blur_floor=40.0,
                min_score=0.55,
                low_quality_floor=0.70,
                min_det_conf=0.6,
            ),
        }
    )


class TrackingConfig(_Base):
    iou_min: float = 0.3
    max_age_frames: int = 12
    min_hits: int = 2
    best_n: int = 5
    emit_every_k: int = 10


class EmbedderConfig(_Base):
    name: str = "sface"
    model: str = "face_recognition_sface_2021dec.onnx"
    dim: int = 128
    model_version: str = "sface-2021dec@0ba9fbfa"


class GalleryMatchingConfig(_Base):
    threshold: float | None = None
    margin: float | None = None
    calibration_id: str | None = None
    dataset_hash: str | None = None
    k: int = 5
    low_quality_mode: Literal["warn", "uncertain"] = "warn"


class CrossSourceConfig(_Base):
    """Cross-source linking threshold and its own calibration provenance.

    t_link stays null until calibration on allowed data. When t_link is set,
    all provenance fields are required so a link can be traced to its data,
    split, model and evidence level. The shipped default remains null.
    """

    t_link: float | None = None
    calibration_id: str | None = None
    dataset_hash: str | None = None
    split_hash: str | None = None
    model_version: str | None = None
    evidence_level: str | None = None
    window_minutes: float = 30.0

    @model_validator(mode="after")
    def _validate_link(self) -> CrossSourceConfig:
        if not math.isfinite(self.window_minutes) or self.window_minutes <= 0:
            raise ValueError("window_minutes must be finite and > 0")
        if self.t_link is None:
            return self
        if not math.isfinite(self.t_link) or not (-1.0 <= self.t_link <= 1.0):
            raise ValueError("t_link must be finite and in [-1, 1]")
        for name in (
            "calibration_id",
            "dataset_hash",
            "split_hash",
            "model_version",
            "evidence_level",
        ):
            value = getattr(self, name)
            if value is None or not str(value).strip():
                raise ValueError(f"t_link requires provenance field: {name}")
        if self.evidence_level not in LINK_EVIDENCE_LEVELS:
            raise ValueError(f"evidence_level must be one of {', '.join(LINK_EVIDENCE_LEVELS)}")
        return self


class MatchingConfig(_Base):
    gallery: GalleryMatchingConfig = GalleryMatchingConfig()
    cross_source: CrossSourceConfig = CrossSourceConfig()


class AnomalyR1Config(_Base):
    enabled: bool = True
    conflict_window_s: float = 10.0


class AnomalyR2Config(_Base):
    flips: int = 2


class AnomalyR3Config(_Base):
    count: int = 5
    window_minutes: float = 10.0


class AnomalyR4Config(_Base):
    enabled: bool = True
    max_clock_skew_s: float = 5.0
    heartbeat_gap_s: float = 10.0


class AnomalyR5Config(_Base):
    enabled: bool = True


class AnomalyConfig(_Base):
    r1: AnomalyR1Config = AnomalyR1Config()
    r2: AnomalyR2Config = AnomalyR2Config()
    r3: AnomalyR3Config = AnomalyR3Config()
    r4: AnomalyR4Config = AnomalyR4Config()
    r5: AnomalyR5Config = AnomalyR5Config()
    zones_file: str = "configs/zones.yaml"
    default_travel_time_s: float = 60.0


class RetentionConfig(_Base):
    events: int = Field(default=30, ge=0)
    anomalies: int = Field(default=90, ge=0)
    audit: int = Field(default=365, ge=0)


class PrivacyConfig(_Base):
    store_raw_frames: bool = False
    store_face_crops: bool = False
    retention_days: RetentionConfig = RetentionConfig()


class RuntimeConfig(_Base):
    ort_threads: int = 2
    workers_per_source_group: int = 1


class AppConfig(_Base):
    version: str = "cfg-0.1.0"
    paths: PathsConfig = PathsConfig()
    sampling: SamplingConfig = SamplingConfig()
    detector: DetectorConfig = DetectorConfig()
    quality: QualityConfig = QualityConfig()
    tracking: TrackingConfig = TrackingConfig()
    embedder: EmbedderConfig = EmbedderConfig()
    matching: MatchingConfig = MatchingConfig()
    anomaly: AnomalyConfig = AnomalyConfig()
    privacy: PrivacyConfig = PrivacyConfig()
    runtime: RuntimeConfig = RuntimeConfig()

    def resolve(self, path: str) -> Path:
        """Resolve a path relative to the repository root when relative."""
        candidate = Path(path)
        return candidate if candidate.is_absolute() else ROOT / candidate


def load_yaml(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"YAML file must contain a mapping: {path}")
    return data


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = Path(path) if path is not None else ROOT / "configs" / "default.yaml"
    return AppConfig.model_validate(load_yaml(cfg_path))


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_hash(config: AppConfig | dict[str, Any]) -> str:
    data = config.model_dump(mode="json") if isinstance(config, AppConfig) else config
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


class SourceEntry(_Base):
    source_id: str
    source_type: Literal["camera", "drone", "file", "unknown"]
    zone: str
    profile: str = "camera"
    adapter: str = "file"


class SourcesConfig(_Base):
    version: str = "sources-0.1.0"
    sources: list[SourceEntry] = Field(default_factory=list)


def load_sources(path: str | Path | None = None) -> SourcesConfig:
    src = Path(path) if path is not None else ROOT / "configs" / "sources.yaml"
    return SourcesConfig.model_validate(load_yaml(src))


class ZonesConfig(_Base):
    version: str = "zones-0.1.0"
    default_travel_time_s: float = 60.0
    travel_times: dict[str, dict[str, float]] = Field(default_factory=dict)

    def min_travel_time(self, zone_a: str | None, zone_b: str | None) -> float:
        """Minimum plausible travel time in seconds between two zones."""
        if zone_a is None or zone_b is None:
            return self.default_travel_time_s
        if zone_a == zone_b:
            return 0.0
        row = self.travel_times.get(zone_a)
        if row and zone_b in row:
            return float(row[zone_b])
        row = self.travel_times.get(zone_b)
        if row and zone_a in row:
            return float(row[zone_a])
        return self.default_travel_time_s


def load_zones(path: str | Path | None = None) -> ZonesConfig:
    zpath = Path(path) if path is not None else ROOT / "configs" / "zones.yaml"
    return ZonesConfig.model_validate(load_yaml(zpath))
