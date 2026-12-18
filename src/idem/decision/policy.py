"""Decision policy loader: calibrated PolicyConfig or UncalibratedPolicy.

A null threshold/margin in configs/default.yaml means "not calibrated": the
system refuses to emit MATCH and returns UNCERTAIN with reason 'uncalibrated'.
"""

from __future__ import annotations

from idem.common.config import GalleryMatchingConfig
from idem.common.decision import (
    Candidate,
    DecisionResult,
    PolicyConfig,
    UncalibratedPolicy,
    evaluate_policy,
)

Decision = DecisionResult


def build_policy(
    cfg: GalleryMatchingConfig,
) -> PolicyConfig | UncalibratedPolicy:
    """Return a calibrated policy if config has all fields, else the uncalibrated wrapper."""
    if cfg.threshold is None or cfg.margin is None:
        return UncalibratedPolicy()
    return PolicyConfig.from_mapping(
        {
            "threshold": cfg.threshold,
            "margin": cfg.margin,
            "calibration_id": cfg.calibration_id,
            "dataset_hash": cfg.dataset_hash,
            "low_quality_mode": cfg.low_quality_mode,
        }
    )


def decide(
    policy: PolicyConfig | UncalibratedPolicy,
    observation_id: str,
    quality_state: str,
    candidates: list[Candidate] | list[tuple[str, float]],
    *,
    evidence_conflict: bool = False,
    model_version: str | None = None,
) -> DecisionResult:
    if isinstance(policy, UncalibratedPolicy):
        return policy.evaluate(
            observation_id,
            quality_state,
            candidates,
            evidence_conflict=evidence_conflict,
            model_version=model_version,
        )
    return evaluate_policy(
        observation_id,
        quality_state,
        candidates,
        policy,
        evidence_conflict=evidence_conflict,
        model_version=model_version,
    )
