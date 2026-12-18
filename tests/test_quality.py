"""Quality gate tests: size, blur, pose, usable."""

from __future__ import annotations

import numpy as np

from idem.common.types import FaceDetection
from idem.detection_quality.base import QualityProfile
from idem.detection_quality.quality import HeuristicQualityGate

WEIGHTS = {"size": 0.30, "blur": 0.30, "pose": 0.20, "occlusion": 0.10, "det_conf": 0.10}
PROFILE = QualityProfile(
    name="camera",
    min_face_px=40,
    max_yaw=45,
    max_pitch=30,
    blur_floor=20.0,
    min_score=0.45,
    low_quality_floor=0.60,
    min_det_conf=0.5,
)
GATE = HeuristicQualityGate(WEIGHTS)


def textured_image(seed: int = 0, size: int = 200) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)


def frontal_landmarks(x: float, y: float, w: float, h: float) -> list[tuple[float, float]]:
    return [
        (x + 0.32 * w, y + 0.38 * h),
        (x + 0.68 * w, y + 0.38 * h),
        (x + 0.50 * w, y + 0.55 * h),
        (x + 0.38 * w, y + 0.72 * h),
        (x + 0.62 * w, y + 0.72 * h),
    ]


def test_usable_face_passes():
    img = textured_image()
    det = FaceDetection((50, 50, 100, 100), frontal_landmarks(50, 50, 100, 100), 0.9)
    q = GATE.assess(img, det, PROFILE)
    assert q.state == "usable"
    assert q.passed_gate
    assert q.issues == []


def test_small_face_rejected():
    img = textured_image()
    det = FaceDetection((50, 50, 20, 20), frontal_landmarks(50, 50, 20, 20), 0.9)
    q = GATE.assess(img, det, PROFILE)
    assert q.state == "insufficient"
    assert "too_small" in q.issues


def test_blurry_face_rejected():
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    det = FaceDetection((50, 50, 100, 100), frontal_landmarks(50, 50, 100, 100), 0.9)
    q = GATE.assess(img, det, PROFILE)
    assert q.state == "insufficient"
    assert "blurry" in q.issues


def test_extreme_pose_rejected():
    img = textured_image()
    landmarks = frontal_landmarks(50, 50, 100, 100)
    landmarks[2] = (145.0, 105.0)  # nose far to the side
    det = FaceDetection((50, 50, 100, 100), landmarks, 0.9)
    q = GATE.assess(img, det, PROFILE)
    assert q.state == "insufficient"
    assert "extreme_pose" in q.issues


def test_low_detector_confidence_rejected():
    img = textured_image()
    det = FaceDetection((50, 50, 100, 100), frontal_landmarks(50, 50, 100, 100), 0.2)
    q = GATE.assess(img, det, PROFILE)
    assert q.state == "insufficient"
