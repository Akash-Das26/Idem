"""Evaluation harness: splits, pairs, metrics, calibration, degradations, scenarios."""

from idem.evaluation.calibration import (
    CalibrationError,
    calibrate,
    calibrate_link,
    load_link_calibration,
    roc_summary,
    write_calibration,
    write_link_calibration,
)
from idem.evaluation.linking import evaluate_link_threshold, summarize_link_events
from idem.evaluation.metrics import (
    anomaly_metrics,
    bootstrap_rate_ci,
    decision_summary,
    dir_at_far,
    fmr_at,
    fmr_fnmr_with_ci,
    fnmr_at,
    rank_k_accuracy,
    roc_points,
    threshold_at_fmr,
)
from idem.evaluation.pairs import (
    build_gallery_probes,
    evaluate_gallery_probes,
    make_pairs,
    read_pairs,
    score_pairs,
    write_pairs,
)
from idem.evaluation.splits import make_splits, read_splits, split_hash, write_splits

__all__ = [
    "CalibrationError",
    "anomaly_metrics",
    "bootstrap_rate_ci",
    "build_gallery_probes",
    "calibrate",
    "calibrate_link",
    "decision_summary",
    "dir_at_far",
    "evaluate_gallery_probes",
    "evaluate_link_threshold",
    "fmr_at",
    "fmr_fnmr_with_ci",
    "fnmr_at",
    "load_link_calibration",
    "make_pairs",
    "make_splits",
    "rank_k_accuracy",
    "read_pairs",
    "read_splits",
    "roc_points",
    "roc_summary",
    "score_pairs",
    "split_hash",
    "summarize_link_events",
    "threshold_at_fmr",
    "write_calibration",
    "write_link_calibration",
    "write_pairs",
    "write_splits",
]
