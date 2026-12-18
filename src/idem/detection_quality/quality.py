"""Heuristic quality gate (camera and drone profiles).

score = w_size*size + w_blur*sharpness + w_pose*pose + w_occ*(1-occlusion) + w_conf*det_conf
Hard rejects: face too small, blur below floor, pose over limit, low detector confidence.
Heuristic methods are marked TO CONFIRM in docs/14 (A-10); they are not calibrated.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from idem.common.types import FaceDetection
from idem.detection_quality.base import QualityProfile, QualityResult, as_bgr


def laplacian_variance(crop: np.ndarray) -> float:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_pose(
    landmarks: list[tuple[float, float]],
) -> dict[str, float]:
    """Heuristic yaw/pitch/roll from 5 landmarks (eye, eye, nose, mouth, mouth).

    yaw: horizontal nose offset from the eye midpoint relative to eye distance.
    pitch: imbalance between eye-to-nose and nose-to-mouth vertical distances.
    roll: angle of the eye line.
    These are coarse heuristics, not a 3D head-pose estimate.
    """
    if len(landmarks) != 5:
        return {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
    re, le, nose, rcm, lcm = [np.asarray(p, dtype=np.float64) for p in landmarks]
    eye_mid = (re + le) / 2.0
    mouth_mid = (rcm + lcm) / 2.0
    eye_dist = float(np.linalg.norm(le - re))
    if eye_dist < 1e-6:
        return {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
    yaw = math.degrees(math.atan2(nose[0] - eye_mid[0], eye_dist)) * 1.0
    upper = float(nose[1] - eye_mid[1])
    lower = float(mouth_mid[1] - nose[1])
    pitch = math.degrees(math.atan2(upper - lower * 0.9, eye_dist))
    roll = math.degrees(math.atan2(float(le[1] - re[1]), float(le[0] - re[0])))
    return {"yaw_deg": round(yaw, 3), "pitch_deg": round(pitch, 3), "roll_deg": round(roll, 3)}


class HeuristicQualityGate:
    version = "quality-0.1.0"

    def __init__(
        self,
        weights: dict[str, float],
        ideal_face_px: float = 112.0,
        blur_ref: float = 100.0,
        occlusion_floor: float = 0.6,
    ) -> None:
        self.weights = weights
        self.ideal_face_px = ideal_face_px
        self.blur_ref = blur_ref
        self.occlusion_floor = occlusion_floor

    def assess(
        self, frame: np.ndarray, det: FaceDetection, profile: QualityProfile
    ) -> QualityResult:
        img = as_bgr(frame)
        h, w = img.shape[:2]
        x, y, bw, bh = det.bbox
        x0 = max(0, int(round(x)))
        y0 = max(0, int(round(y)))
        x1 = min(w, int(round(x + bw)))
        y1 = min(h, int(round(y + bh)))
        crop = img[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else img[:0, :0]

        issues: list[str] = []
        hard_reject = False

        face_w, face_h = float(bw), float(bh)
        size_score = max(0.0, min(1.0, face_w / max(self.ideal_face_px, 1e-6)))
        if face_w < profile.min_face_px:
            issues.append("too_small")
            hard_reject = True

        lap_var = laplacian_variance(crop) if crop.size else 0.0
        sharpness = max(0.0, min(1.0, lap_var / max(self.blur_ref, 1e-6)))
        blur_score = 1.0 - sharpness
        if lap_var < profile.blur_floor:
            issues.append("blurry")
            hard_reject = True

        pose = estimate_pose(det.landmarks)
        yaw, pitch = abs(pose["yaw_deg"]), abs(pose["pitch_deg"])
        pose_penalty = min(
            1.0, 0.5 * yaw / max(profile.max_yaw, 1e-6) + 0.5 * pitch / max(profile.max_pitch, 1e-6)
        )
        pose_score = 1.0 - pose_penalty
        if yaw > profile.max_yaw or pitch > profile.max_pitch:
            issues.append("extreme_pose")
            hard_reject = True

        # Conservative occlusion heuristic: a landmark outside the face box suggests partial face.
        occlusion_score = 0.0
        for lx, ly in det.landmarks:
            if lx < x or lx > x + bw or ly < y or ly > y + bh:
                occlusion_score = max(occlusion_score, 0.8)
                break
        if occlusion_score >= self.occlusion_floor:
            issues.append("occluded")
            hard_reject = True

        det_conf = max(0.0, min(1.0, float(det.confidence)))
        if det_conf < profile.min_det_conf:
            issues.append("other")
            hard_reject = True

        wts = self.weights
        score = (
            wts["size"] * size_score
            + wts["blur"] * sharpness
            + wts["pose"] * pose_score
            + wts["occlusion"] * (1.0 - occlusion_score)
            + wts["det_conf"] * det_conf
        )
        score = max(0.0, min(1.0, score))

        if hard_reject or score < profile.min_score:
            state = "insufficient"
        elif score < profile.low_quality_floor:
            state = "low_quality"
        else:
            state = "usable"

        return QualityResult(
            state=state,
            score=round(score, 4),
            face_size_px=(round(face_w, 2), round(face_h, 2)),
            blur_score=round(blur_score, 4),
            occlusion_score=round(occlusion_score, 4),
            pose=pose,
            issues=sorted(set(issues)),
        )
