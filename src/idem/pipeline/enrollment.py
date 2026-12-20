"""Gallery enrollment helpers (consent-gated; synthetic/consented data only)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from idem.alignment.align import align_face
from idem.detection_quality.base import as_bgr
from idem.pipeline.single_stream import SingleStreamPipeline


def embed_frame(
    pipeline: SingleStreamPipeline, image: np.ndarray, profile_name: str = "camera"
) -> list[np.ndarray]:
    """Detect, quality-gate, align and embed all usable faces in one image."""
    from idem.detection_quality.base import QualityProfile

    p = pipeline.cfg.quality.profiles[profile_name]
    profile = QualityProfile(
        name=profile_name,
        min_face_px=p.min_face_px,
        max_yaw=p.max_yaw,
        max_pitch=p.max_pitch,
        blur_floor=p.blur_floor,
        min_score=p.min_score,
        low_quality_floor=p.low_quality_floor,
        min_det_conf=p.min_det_conf,
    )
    embeddings: list[np.ndarray] = []
    img = as_bgr(image)
    for det in pipeline.detector.detect(img):
        quality = pipeline.quality_gate.assess(img, det, profile)
        if quality.state == "insufficient":
            continue
        try:
            crop = align_face(img, det.landmarks)
            embeddings.append(pipeline.embedder.embed(crop[None, ...])[0])
        except (ValueError, np.linalg.LinAlgError, cv2.error):
            continue
    return embeddings


def enroll_from_folder(
    pipeline: SingleStreamPipeline,
    folder: str | Path,
    *,
    actor: str,
    consent_recorded: bool,
    profile_name: str = "camera",
) -> dict[str, int]:
    """Enroll subfolders (one identity per subfolder) into the pipeline gallery."""
    if not consent_recorded:
        raise PermissionError("enrollment refused: consent_recorded must be true")
    if not actor:
        raise PermissionError("enrollment refused: actor is required")
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"gallery folder not found: {root}")
    enrolled: dict[str, int] = {}
    for identity_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        vectors: list[np.ndarray] = []
        for image_path in sorted(identity_dir.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            vectors.extend(embed_frame(pipeline, image, profile_name))
        if vectors:
            pipeline.gallery.enroll(
                identity_dir.name,
                np.stack(vectors),
                actor=actor,
                model_version=pipeline.embedder.version,
                consent_recorded=consent_recorded,
            )
            enrolled[identity_dir.name] = len(vectors)
    return enrolled
