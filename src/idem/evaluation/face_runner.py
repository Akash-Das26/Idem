"""Face-image extraction for evaluation runs: detect -> quality -> align -> embed.

Each image yields one record (detected flag, quality state/score/issues, timings)
and, when it passes the quality gate, one L2-normalized embedding. Images with no
face or an insufficient-quality face are kept in the record arrays with no
embedding so that evaluation can report detection/quality failures honestly.
"""

from __future__ import annotations

import json
import multiprocessing
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from idem.alignment.align import align_face
from idem.common.config import AppConfig, load_config
from idem.common.types import FaceDetection
from idem.detection_quality.base import QualityProfile
from idem.detection_quality.quality import HeuristicQualityGate
from idem.detection_quality.yunet import YuNetDetector
from idem.embedding.sface import SFaceEmbedder
from idem.evaluation.degradations import EVAL_DEGRADATIONS

_WORKER: dict[str, Any] = {}


def quality_profile(cfg: AppConfig, name: str) -> QualityProfile:
    raw = cfg.quality.profiles[name]
    return QualityProfile(
        name=name,
        min_face_px=raw.min_face_px,
        max_yaw=raw.max_yaw,
        max_pitch=raw.max_pitch,
        blur_floor=raw.blur_floor,
        min_score=raw.min_score,
        low_quality_floor=raw.low_quality_floor,
        min_det_conf=raw.min_det_conf,
    )


def load_identity_map(path: str | Path) -> dict[str, str]:
    """Read a two-column ``image_id identity`` text file (e.g. CelebA identity file)."""
    result: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        image_id, identity = parts
        result[image_id] = identity
    return result


def load_attributes(path: str | Path) -> tuple[dict[str, dict[str, bool]], list[str]]:
    """Read CelebA-style attribute CSV (header ``image_id,attr...``; values -1/1)."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return {}, []
    header = [cell.strip() for cell in lines[0].split(",")]
    attributes = header[1:]
    rows: dict[str, dict[str, bool]] = {}
    for line in lines[1:]:
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != len(header):
            continue
        rows[cells[0]] = {attr: cells[i + 1] == "1" for i, attr in enumerate(attributes)}
    return rows, attributes


def _select_face(detections: list[FaceDetection]) -> FaceDetection | None:
    if not detections:
        return None
    return max(detections, key=lambda d: float(d.bbox[2]) * float(d.bbox[3]))


def _init_worker(
    config_path: str | None,
    profile_name: str,
    ort_threads: int,
    degradation: str | None,
) -> None:
    cv2.setNumThreads(1)
    cfg = load_config(config_path) if config_path else load_config()
    models_dir = cfg.resolve(cfg.paths.models_dir)
    _WORKER.clear()
    _WORKER["cfg"] = cfg
    _WORKER["profile"] = quality_profile(cfg, profile_name)
    _WORKER["detector"] = YuNetDetector(
        models_dir / cfg.detector.model,
        input_size=cfg.detector.input_size,
        conf_min=cfg.detector.conf_min,
        nms_iou=cfg.detector.nms_iou,
        max_faces=cfg.detector.max_faces,
        ort_threads=ort_threads,
        version=cfg.detector.model_version,
    )
    _WORKER["gate"] = HeuristicQualityGate(
        weights=cfg.quality.weights.model_dump(),
        ideal_face_px=cfg.quality.ideal_face_px,
        blur_ref=cfg.quality.blur_ref,
        occlusion_floor=cfg.quality.occlusion_floor,
    )
    _WORKER["embedder"] = SFaceEmbedder(
        models_dir / cfg.embedder.model,
        dim=cfg.embedder.dim,
        ort_threads=ort_threads,
        version=cfg.embedder.model_version,
    )
    _WORKER["degradation"] = degradation


def _degrade(image: np.ndarray, name: str | None) -> np.ndarray:
    if not name:
        return image
    fn = EVAL_DEGRADATIONS.get(name)
    if fn is None:
        raise ValueError(f"unknown degradation: {name}")
    degraded: np.ndarray = fn(image)  # type: ignore[operator]
    return degraded


def process_image(
    image_id: str,
    identity: str,
    image_path: Path,
    *,
    detector: YuNetDetector,
    gate: HeuristicQualityGate,
    embedder: SFaceEmbedder,
    profile: QualityProfile,
    degradation: str | None = None,
) -> dict[str, Any]:
    """Run the full single-face pipeline on one image and return one record."""
    record: dict[str, Any] = {
        "image_id": image_id,
        "identity": identity,
        "detected": False,
        "quality_state": "decode_error",
        "quality_score": 0.0,
        "issues": "",
        "det_conf": 0.0,
        "embedding": None,
        "detect_ms": 0.0,
        "quality_ms": 0.0,
        "align_ms": 0.0,
        "embed_ms": 0.0,
        "error": "",
    }
    t0 = time.perf_counter()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        record["error"] = "decode_error"
        record["detect_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return record
    if degradation:
        image = _degrade(image, degradation)

    t1 = time.perf_counter()
    detections = detector.detect(image)
    record["detect_ms"] = round((time.perf_counter() - t1) * 1000.0, 3)
    chosen = _select_face(detections)
    if chosen is None:
        record["quality_state"] = "no_face"
        record["issues"] = "no_face"
        return record
    record["detected"] = True
    record["det_conf"] = round(float(chosen.confidence), 6)

    t2 = time.perf_counter()
    quality = gate.assess(image, chosen, profile)
    record["quality_ms"] = round((time.perf_counter() - t2) * 1000.0, 3)
    record["quality_state"] = quality.state
    record["quality_score"] = float(quality.score)
    record["issues"] = ";".join(quality.issues)
    if not quality.passed_gate:
        return record

    t3 = time.perf_counter()
    try:
        aligned = align_face(image, chosen.landmarks)
    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        record["quality_state"] = "alignment_error"
        record["issues"] = "alignment_error"
        record["error"] = f"alignment_error: {type(exc).__name__}"
        return record
    finally:
        record["align_ms"] = round((time.perf_counter() - t3) * 1000.0, 3)
    t4 = time.perf_counter()
    try:
        embedding = embedder.embed(aligned)[0]
    except Exception as exc:  # noqa: BLE001 - one bad image must not abort the run
        record["quality_state"] = "embedding_error"
        record["issues"] = "embedding_error"
        record["error"] = f"embedding_error: {type(exc).__name__}"
        return record
    finally:
        record["embed_ms"] = round((time.perf_counter() - t4) * 1000.0, 3)
    record["embedding"] = [float(v) for v in embedding]
    return record


def _process_chunk(
    chunk: list[tuple[str, str]],
    image_dir: str,
) -> list[dict[str, Any]]:
    detector: YuNetDetector = _WORKER["detector"]
    gate: HeuristicQualityGate = _WORKER["gate"]
    embedder: SFaceEmbedder = _WORKER["embedder"]
    profile: QualityProfile = _WORKER["profile"]
    degradation: str | None = _WORKER["degradation"]
    out: list[dict[str, Any]] = []
    base = Path(image_dir)
    for image_id, identity in chunk:
        out.append(
            process_image(
                image_id,
                identity,
                base / image_id,
                detector=detector,
                gate=gate,
                embedder=embedder,
                profile=profile,
                degradation=degradation,
            )
        )
    return out


def extract_faces(
    image_dir: str | Path,
    items: list[tuple[str, str]],
    *,
    config_path: str | Path | None = None,
    profile_name: str = "camera",
    workers: int = 1,
    ort_threads: int = 1,
    degradation: str | None = None,
    chunk_size: int = 64,
    progress: bool = True,
) -> dict[str, Any]:
    """Process ``(image_id, identity)`` items and return stacked arrays.

    Returns a dict with per-image arrays (``image_ids``, ``identities``,
    ``detected``, ``quality_state``, ``quality_score``, ``quality_issues``,
    latency arrays), the embedded subset (``embeddings``, ``embedded_image_ids``,
    ``embedded_identities``), aggregate ``stats`` and the raw ``records`` count.
    """
    started = time.perf_counter()
    cfg = load_config(config_path) if config_path else load_config()
    cfg_str = str(Path(config_path).resolve()) if config_path else None
    records: list[dict[str, Any]] = []

    if workers <= 1:
        _init_worker(cfg_str, profile_name, ort_threads, degradation)
        base = Path(image_dir)
        detector: YuNetDetector = _WORKER["detector"]
        gate: HeuristicQualityGate = _WORKER["gate"]
        embedder: SFaceEmbedder = _WORKER["embedder"]
        profile: QualityProfile = _WORKER["profile"]
        for index, (image_id, identity) in enumerate(items, start=1):
            records.append(
                process_image(
                    image_id,
                    identity,
                    base / image_id,
                    detector=detector,
                    gate=gate,
                    embedder=embedder,
                    profile=profile,
                    degradation=degradation,
                )
            )
            if progress and index % 2000 == 0:
                print(f"  processed {index}/{len(items)} images", flush=True)
    else:
        chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
        done = 0
        # Spawn avoids forking a process that has already loaded ONNX Runtime sessions
        # (fork after ORT init can deadlock in the child).
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(cfg_str, profile_name, ort_threads, degradation),
        ) as pool:
            for chunk_records in pool.map(_process_chunk, chunks, [str(image_dir)] * len(chunks)):
                records.extend(chunk_records)
                done += len(chunk_records)
                if progress and done % 4000 < chunk_size:
                    print(f"  processed {done}/{len(items)} images", flush=True)

    images = [r["image_id"] for r in records]
    identities = [r["identity"] for r in records]
    embedded = [r for r in records if r["embedding"] is not None]
    embedding_index: list[int] = []
    next_index = 0
    for record in records:
        if record["embedding"] is not None:
            embedding_index.append(next_index)
            next_index += 1
        else:
            embedding_index.append(-1)
    embeddings = (
        np.asarray([r["embedding"] for r in embedded], dtype=np.float32)
        if embedded
        else np.zeros((0, int(cfg.embedder.dim)), dtype=np.float32)
    )
    wall_s = max(time.perf_counter() - started, 1e-9)
    stats = {
        "images_processed": len(records),
        "faces_detected": int(sum(1 for r in records if r["detected"])),
        "embeddings": len(embedded),
        "quality_passing": len(embedded),
        "no_face": int(sum(1 for r in records if r["quality_state"] == "no_face")),
        "decode_error": int(sum(1 for r in records if r["quality_state"] == "decode_error")),
        "insufficient_quality": int(
            sum(1 for r in records if r["quality_state"] == "insufficient")
        ),
        "usable": int(sum(1 for r in records if r["quality_state"] == "usable")),
        "low_quality": int(sum(1 for r in records if r["quality_state"] == "low_quality")),
        "processing_errors": int(
            sum(1 for r in records if r["quality_state"] in ("alignment_error", "embedding_error"))
        ),
        "wall_seconds": round(wall_s, 3),
        "images_per_second": round(len(records) / wall_s, 3),
        "workers": workers,
        "ort_threads": ort_threads,
        "profile": profile_name,
        "degradation": degradation or "none",
    }
    return {
        "image_ids": np.asarray(images, dtype=str),
        "identities": np.asarray(identities, dtype=str),
        "detected": np.asarray([1 if r["detected"] else 0 for r in records], dtype=np.int8),
        "quality_state": np.asarray([r["quality_state"] for r in records], dtype=str),
        "quality_score": np.asarray([r["quality_score"] for r in records], dtype=np.float32),
        "quality_issues": np.asarray([r["issues"] for r in records], dtype=str),
        "det_conf": np.asarray([r["det_conf"] for r in records], dtype=np.float32),
        "detect_ms": np.asarray([r["detect_ms"] for r in records], dtype=np.float32),
        "quality_ms": np.asarray([r["quality_ms"] for r in records], dtype=np.float32),
        "align_ms": np.asarray([r["align_ms"] for r in records], dtype=np.float32),
        "embed_ms": np.asarray([r["embed_ms"] for r in records], dtype=np.float32),
        "embedding_index": np.asarray(embedding_index, dtype=np.int32),
        "embeddings": embeddings,
        "embedded_image_ids": np.asarray([r["image_id"] for r in embedded], dtype=str),
        "embedded_identities": np.asarray([r["identity"] for r in embedded], dtype=str),
        "stats": stats,
    }


def save_face_arrays(out_dir: str | Path, result: dict[str, Any]) -> tuple[Path, Path]:
    """Write ``faces.npz`` (all images + quality), stats JSON and ``embeddings.npz``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    faces_path = out / "faces.npz"
    np.savez(
        faces_path,
        image_ids=result["image_ids"],
        identities=result["identities"],
        detected=result["detected"],
        quality_state=result["quality_state"],
        quality_score=result["quality_score"],
        quality_issues=result["quality_issues"],
        det_conf=result["det_conf"],
        detect_ms=result["detect_ms"],
        quality_ms=result["quality_ms"],
        align_ms=result["align_ms"],
        embed_ms=result["embed_ms"],
        embedding_index=result["embedding_index"],
        embeddings=result["embeddings"],
    )
    (out / "faces_stats.json").write_text(
        json.dumps(result.get("stats", {}), indent=2, sort_keys=True), encoding="utf-8"
    )
    emb_path = out / "embeddings.npz"
    np.savez(
        emb_path,
        embeddings=result["embeddings"],
        identities=result["embedded_identities"],
        image_ids=result["embedded_image_ids"],
    )
    return faces_path, emb_path


def load_face_arrays(path: str | Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=False)
    result: dict[str, Any] = {key: data[key] for key in data.files}
    stats_path = Path(path).parent / "faces_stats.json"
    result["stats"] = (
        json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    )
    return result


def latency_probe(
    image_dir: str | Path,
    items: list[tuple[str, str]],
    *,
    config_path: str | Path | None = None,
    profile_name: str = "camera",
    ort_threads: int = 2,
) -> dict[str, Any]:
    """Single-process latency/RSS probe (models loaded once, sequential images)."""
    cfg_str = str(Path(config_path).resolve()) if config_path else None
    _init_worker(cfg_str, profile_name, ort_threads, None)
    detector: YuNetDetector = _WORKER["detector"]
    gate: HeuristicQualityGate = _WORKER["gate"]
    embedder: SFaceEmbedder = _WORKER["embedder"]
    profile: QualityProfile = _WORKER["profile"]
    base = Path(image_dir)
    records = []
    for image_id, identity in items:
        record = process_image(
            image_id,
            identity,
            base / image_id,
            detector=detector,
            gate=gate,
            embedder=embedder,
            profile=profile,
            degradation=None,
        )
        record.pop("embedding", None)
        records.append(record)
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    return {"records": records, "rss_mb": rss_mb, "ort_threads": ort_threads}
