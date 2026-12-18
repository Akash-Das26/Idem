"""Threshold calibration on validation pairs only (docs/07 section 6, docs/09).

Stub runs never calibrate. The test split is never used here.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from idem.common.decision import PolicyConfig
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
