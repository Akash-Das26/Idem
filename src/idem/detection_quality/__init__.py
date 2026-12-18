"""Face detection and the quality gate."""

from idem.detection_quality.base import (
    Detector,
    QualityGate,
    QualityProfile,
    QualityResult,
    as_bgr,
)
from idem.detection_quality.quality import HeuristicQualityGate, estimate_pose, laplacian_variance
from idem.detection_quality.stub import StubDetector
from idem.detection_quality.yunet import YuNetDetector

__all__ = [
    "Detector",
    "HeuristicQualityGate",
    "QualityGate",
    "QualityProfile",
    "QualityResult",
    "StubDetector",
    "YuNetDetector",
    "as_bgr",
    "estimate_pose",
    "laplacian_variance",
]
