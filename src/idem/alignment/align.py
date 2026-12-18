"""Five-point similarity alignment to a 112x112 crop (SFace template).

Uses the same destination landmarks and Umeyama-style similarity solution as
OpenCV's FaceRecognizerSF.alignCrop. No detail invention (no super-resolution).
"""

from __future__ import annotations

import cv2
import numpy as np

from idem.detection_quality.base import as_bgr

OUTPUT_SIZE = 112
DST_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def similarity_transform(src: np.ndarray, dst: np.ndarray = DST_POINTS) -> np.ndarray:
    """Return a 2x3 similarity transform mapping src points to dst points."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != (5, 2) or dst.shape != (5, 2):
        raise ValueError("expected 5 source and 5 destination landmarks")
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    a = (dst_demean.T @ src_demean) / 5.0
    d = np.array([1.0, 1.0])
    if np.linalg.det(a) < 0:
        d[1] = -1.0
    u, s, vt = np.linalg.svd(a)
    rank = int(np.sum(s > s.max() * 2 * np.finfo(np.float32).tiny))
    if rank == 1:
        if (np.linalg.det(u) * np.linalg.det(vt)) > 0:
            t = u @ vt
        else:
            t = u @ np.diag([d[0], -d[1]]) @ vt
    else:
        t = u @ np.diag(d) @ vt
    var = float(np.sum(src_demean * src_demean) / 5.0)
    if var < 1e-12:
        raise ValueError("degenerate landmarks: zero spread")
    scale = float((s * d).sum() / var)
    ts = t @ src_mean
    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = t * scale
    m[:, 2] = dst_mean - ts * scale
    return m


def align_face(frame: np.ndarray, landmarks: list[tuple[float, float]]) -> np.ndarray:
    """Warp the frame so the 5 landmarks match the 112x112 template."""
    img = as_bgr(frame)
    if len(landmarks) != 5:
        raise ValueError("alignment needs exactly 5 landmarks")
    matrix = similarity_transform(np.asarray(landmarks, dtype=np.float64))
    return cv2.warpAffine(
        img,
        matrix,
        (OUTPUT_SIZE, OUTPUT_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
