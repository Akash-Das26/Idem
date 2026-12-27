"""Threshold calibration on validation pairs only (docs/07 section 6, docs/09).

Stub runs never calibrate. The test split is never used here.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from idem.common.decision import LINK_EVIDENCE_LEVELS, LinkCalibration, PolicyConfig
from idem.common.errors import ConfigError
from idem.common.time import utcnow
from idem.evaluation.metrics import fmr_at, fnmr_at, roc_points, threshold_at_fmr


class CalibrationError(RuntimeError):
    pass


def calibrate(
    genuine_scores: list[float],
    impostor_scores: list[float],
    *,
    target_fmr: float = 1e-3,
    max_uncertain_rate: float = 0.20,
    validation_margins: list[float] | None = None,
    dataset_hash: str = "unknown",
    split_hash: str | None = None,
    model_version: str = "unknown",
    calibrated_at: datetime | None = None,
    margin_grid: tuple[float, ...] = (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10),
) -> dict[str, Any]:
    if model_version.startswith("stub-"):
        raise CalibrationError("stub models cannot be calibrated; reports are not evidence")
    if not genuine_scores or not impostor_scores:
        raise CalibrationError("need genuine and impostor validation scores")
    if not 0.0 < target_fmr < 1.0:
        raise CalibrationError("target_fmr must be in (0, 1)")

    chosen = threshold_at_fmr(genuine_scores, impostor_scores, target_fmr)
    threshold = float(chosen["threshold"])
    if threshold > 1.0:
        # No feasible operating point below FMR target; use highest score boundary.
        threshold = 1.0

    # Margin: choose the largest grid margin whose estimated uncertain rate among
    # probes passing the threshold stays within the cap. Requires top1-top2 margins
    # observed on validation probes; absent that data, margin stays 0.0.
    margin = 0.0
    uncertain_rate = 0.0
    if validation_margins:
        passing = [m for m in validation_margins if m >= 0.0]
        if passing:
            best_margin = 0.0
            for candidate in margin_grid:
                rate = sum(1 for m in passing if m < candidate - 1e-9) / len(passing)
                if rate <= max_uncertain_rate + 1e-12:
                    best_margin = candidate
                else:
                    break
            margin = best_margin
            uncertain_rate = sum(1 for m in passing if m < margin - 1e-9) / len(passing)

    at = calibrated_at or utcnow()
    body = {
        "threshold": round(threshold, 6),
        "margin": round(margin, 6),
        "target_fmr": target_fmr,
        "max_uncertain_rate": max_uncertain_rate,
        "achieved_fmr": fmr_at(impostor_scores, threshold),
        "achieved_fnmr": fnmr_at(genuine_scores, threshold),
        "uncertain_rate_estimate": uncertain_rate,
        "dataset_hash": dataset_hash,
        "split_hash": split_hash or "unknown",
        "model_version": model_version,
        "n_genuine_pairs": len(genuine_scores),
        "n_impostor_pairs": len(impostor_scores),
        "calibrated_at": at.isoformat(),
        "split": "validation",
    }
    short = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    calibration_id = f"thr-{at.strftime('%Y%m%d')}-{short}"
    body["calibration_id"] = calibration_id
    body["low_quality_mode"] = "warn"
    # Validate as a PolicyConfig before returning.
    PolicyConfig.from_mapping(body)
    return body


def write_calibration(path: str | Path, calibration: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(calibration, indent=2, sort_keys=True), encoding="utf-8")


def _validate_link_scores(scores: list[float], name: str) -> None:
    if not scores:
        raise CalibrationError(f"need {name} validation scores")
    for score in scores:
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise CalibrationError(f"{name} score is not a number")
        if not math.isfinite(score) or not (-1.0 <= float(score) <= 1.0):
            raise CalibrationError(f"{name} score must be finite and in [-1, 1]")


def calibrate_link(
    genuine_link_scores: list[float],
    impostor_link_scores: list[float],
    *,
    target_false_link_rate: float = 1e-3,
    dataset_hash: str = "unknown",
    split_hash: str | None = None,
    model_version: str = "unknown",
    evidence_level: str = "development",
    calibrated_at: datetime | None = None,
) -> dict[str, Any]:
    """Fit a cross-source linking threshold on validation link scores only.

    Returns a calibration block separate from the gallery threshold, with its
    own provenance. A CelebA-derived value is a development value only and is
    not evidence of cross-camera performance; keep the shipped default null
    until consented multi-source data exists.
    """
    if model_version.startswith("stub-"):
        raise CalibrationError("stub models cannot be calibrated; reports are not evidence")
    _validate_link_scores(genuine_link_scores, "genuine link")
    _validate_link_scores(impostor_link_scores, "impostor link")
    if not math.isfinite(target_false_link_rate) or not (0.0 < target_false_link_rate < 1.0):
        raise CalibrationError("target_false_link_rate must be in (0, 1)")
    if evidence_level not in LINK_EVIDENCE_LEVELS:
        raise CalibrationError(f"evidence_level must be one of {', '.join(LINK_EVIDENCE_LEVELS)}")
    if not dataset_hash.strip() or not (split_hash or "unknown").strip():
        raise CalibrationError("dataset_hash and split_hash must be non-empty")
    chosen = threshold_at_fmr(genuine_link_scores, impostor_link_scores, target_false_link_rate)
    t_link = min(1.0, float(chosen["threshold"]))
    at = calibrated_at or utcnow()
    body: dict[str, Any] = {
        "t_link": round(t_link, 6),
        "target_false_link_rate": target_false_link_rate,
        "achieved_false_link_rate": fmr_at(impostor_link_scores, t_link),
        "achieved_missed_link_rate": fnmr_at(genuine_link_scores, t_link),
        "n_genuine_link_pairs": len(genuine_link_scores),
        "n_impostor_link_pairs": len(impostor_link_scores),
        "dataset_hash": dataset_hash,
        "split_hash": split_hash or "unknown",
        "model_version": model_version,
        "evidence_level": evidence_level,
        "calibrated_at": at.isoformat(),
        "split": "validation",
    }
    short = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    body["calibration_id"] = f"link-{at.strftime('%Y%m%d')}-{short}"
    note = (
        "development value only; not evidence of cross-camera performance"
        if evidence_level == "development"
        else "calibrated on validation data at the stated evidence level"
    )
    body["provenance"] = {
        "kind": "cross_source_link",
        "evidence_level": evidence_level,
        "dataset_hash": dataset_hash,
        "split_hash": split_hash or "unknown",
        "model_version": model_version,
        "split": "validation",
        "note": note,
    }
    try:
        LinkCalibration.from_mapping(body)
    except ConfigError as exc:
        raise CalibrationError(str(exc)) from exc
    return body


def write_link_calibration(path: str | Path, calibration: dict[str, Any]) -> None:
    try:
        LinkCalibration.from_mapping(calibration)
    except ConfigError as exc:
        raise CalibrationError(f"invalid link calibration: {exc}") from exc
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(calibration, indent=2, sort_keys=True), encoding="utf-8")


def load_link_calibration(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CalibrationError(f"cannot read link calibration: {exc}") from exc
    if not isinstance(data, dict):
        raise CalibrationError("link calibration must be a JSON object")
    try:
        LinkCalibration.from_mapping(data)
    except ConfigError as exc:
        raise CalibrationError(f"invalid link calibration: {exc}") from exc
    return data


def roc_summary(genuine_scores: list[float], impostor_scores: list[float]) -> dict[str, Any]:
    points = roc_points(genuine_scores, impostor_scores)
    return {
        "n_points": len(points),
        "fnmr_at_fmr": {
            "1e-2": _fnmr_at_fmr(genuine_scores, impostor_scores, 1e-2),
            "1e-3": _fnmr_at_fmr(genuine_scores, impostor_scores, 1e-3),
            "1e-4": _fnmr_at_fmr(genuine_scores, impostor_scores, 1e-4),
        },
    }


def _fnmr_at_fmr(genuine: list[float], impostor: list[float], target: float) -> float:
    chosen = threshold_at_fmr(genuine, impostor, target)
    return float(chosen["fnmr"])
