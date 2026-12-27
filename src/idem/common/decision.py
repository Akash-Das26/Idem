"""Pure 1:N re-identification decision policy (docs/07_decision_policy.md).

Rules R-1..R-8 and test cases TC-01..TC-21. Similarity is not a probability.
A match requires both a calibrated threshold and a margin over the second-best
candidate. Config errors raise ConfigError at load time (D-11); they are never
a per-person outcome.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from idem.common.errors import ConfigError

EPS = 1e-9
PrimaryOutcome = Literal["match", "no_match", "uncertain", "insufficient_quality"]
LINK_EVIDENCE_LEVELS = ("development", "consented", "target_domain")


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class PolicyConfig:
    """Calibrated 1:N decision configuration."""

    threshold: float
    margin: float
    calibration_id: str
    dataset_hash: str
    low_quality_mode: Literal["warn", "uncertain"] = "warn"

    def __post_init__(self) -> None:
        if not _is_finite_number(self.threshold) or not (-1.0 <= self.threshold <= 1.0):
            raise ConfigError(
                "threshold must be finite and in [-1, 1]", "config_invalid", "threshold"
            )
        if not _is_finite_number(self.margin) or self.margin < 0:
            raise ConfigError("margin must be finite and >= 0", "config_invalid", "margin")
        if not isinstance(self.calibration_id, str) or not self.calibration_id.strip():
            raise ConfigError(
                "calibration_id must be a non-empty string", "config_invalid", "calibration_id"
            )
        if not isinstance(self.dataset_hash, str) or not self.dataset_hash.strip():
            raise ConfigError(
                "dataset_hash must be a non-empty string", "config_invalid", "dataset_hash"
            )
        if self.low_quality_mode not in ("warn", "uncertain"):
            raise ConfigError(
                "low_quality_mode must be 'warn' or 'uncertain'",
                "config_invalid",
                "low_quality_mode",
            )

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None) -> PolicyConfig:
        """Build from a config mapping; raise ConfigError(config_missing/invalid)."""
        if mapping is None:
            raise ConfigError("policy config is missing", "config_missing")
        if not isinstance(mapping, dict):
            raise ConfigError("policy config must be a mapping", "config_invalid")
        required = ("threshold", "margin", "calibration_id", "dataset_hash")
        for key in required:
            if key not in mapping or mapping[key] is None:
                raise ConfigError(f"policy config field is missing: {key}", "config_missing", key)
        return cls(
            threshold=mapping["threshold"],
            margin=mapping["margin"],
            calibration_id=mapping["calibration_id"],
            dataset_hash=mapping["dataset_hash"],
            low_quality_mode=mapping.get("low_quality_mode", "warn"),
        )


@dataclass(frozen=True)
class LinkCalibration:
    """Cross-source linking calibration with its own provenance.

    Separate from the gallery threshold policy: linking uses cosine similarity
    between observations from different sources and has its own threshold,
    dataset hash, split hash, model version and evidence level.
    """

    t_link: float
    calibration_id: str
    dataset_hash: str
    split_hash: str
    model_version: str
    evidence_level: str
    target_false_link_rate: float = 1e-3

    def __post_init__(self) -> None:
        if not _is_finite_number(self.t_link) or not (-1.0 <= self.t_link <= 1.0):
            raise ConfigError("t_link must be finite and in [-1, 1]", "config_invalid", "t_link")
        for name in (
            "calibration_id",
            "dataset_hash",
            "split_hash",
            "model_version",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"{name} must be a non-empty string", "config_invalid", name)
        if self.evidence_level not in LINK_EVIDENCE_LEVELS:
            raise ConfigError(
                f"evidence_level must be one of {', '.join(LINK_EVIDENCE_LEVELS)}",
                "config_invalid",
                "evidence_level",
            )
        if not _is_finite_number(self.target_false_link_rate) or not (
            0.0 < self.target_false_link_rate < 1.0
        ):
            raise ConfigError(
                "target_false_link_rate must be in (0, 1)",
                "config_invalid",
                "target_false_link_rate",
            )

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None) -> LinkCalibration:
        if mapping is None:
            raise ConfigError("link calibration is missing", "config_missing")
        if not isinstance(mapping, dict):
            raise ConfigError("link calibration must be a mapping", "config_invalid")
        required = (
            "t_link",
            "calibration_id",
            "dataset_hash",
            "split_hash",
            "model_version",
            "evidence_level",
        )
        for key in required:
            if key not in mapping or mapping[key] is None:
                raise ConfigError(
                    f"link calibration field is missing: {key}", "config_missing", key
                )
        return cls(
            t_link=mapping["t_link"],
            calibration_id=mapping["calibration_id"],
            dataset_hash=mapping["dataset_hash"],
            split_hash=mapping["split_hash"],
            model_version=mapping["model_version"],
            evidence_level=mapping["evidence_level"],
            target_false_link_rate=mapping.get("target_false_link_rate", 1e-3),
        )


@dataclass(frozen=True)
class Candidate:
    identity_id: str
    score: float


@dataclass(frozen=True)
class DecisionResult:
    observation_id: str
    primary_outcome: PrimaryOutcome
    reason_code: str
    candidate_identity_id: str | None = None
    top_score: float | None = None
    second_score: float | None = None
    margin_observed: float | None = None
    threshold_used: float | None = None
    margin_used: float | None = None
    calibration_id: str | None = None
    model_version: str | None = None
    quality_state: str | None = None
    quality_warning: bool = False
    anomaly_event_ids: list[str] = field(default_factory=list)
    review_required: bool = False


def validate_score(score: Any) -> bool:
    """Every candidate score must be finite and in [-1, 1] (R-3)."""
    return _is_finite_number(score) and -1.0 <= float(score) <= 1.0


def evaluate_policy(
    observation_id: str,
    quality_state: str,
    candidates: list[Candidate] | list[tuple[str, float]],
    config: PolicyConfig,
    *,
    evidence_conflict: bool = False,
    model_version: str | None = None,
) -> DecisionResult:
    """Apply rules R-1..R-8 in order and return a DecisionResult."""
    normalized: list[Candidate] = [
        c if isinstance(c, Candidate) else Candidate(identity_id=c[0], score=c[1])
        for c in candidates
    ]

    def result(
        outcome: PrimaryOutcome,
        reason: str,
        *,
        candidate_identity_id: str | None = None,
        top_score: float | None = None,
        second_score: float | None = None,
        margin_observed: float | None = None,
        quality_warning: bool = False,
        review_required: bool = False,
    ) -> DecisionResult:
        return DecisionResult(
            observation_id=observation_id,
            primary_outcome=outcome,
            reason_code=reason,
            candidate_identity_id=candidate_identity_id,
            top_score=top_score,
            second_score=second_score,
            margin_observed=margin_observed,
            threshold_used=config.threshold,
            margin_used=config.margin,
            calibration_id=config.calibration_id,
            model_version=model_version,
            quality_state=quality_state,
            quality_warning=quality_warning,
            review_required=review_required,
        )

    # R-1: quality gate first; scores are ignored.
    if quality_state == "insufficient":
        return result("insufficient_quality", "low_quality_input", review_required=True)

    # R-2: no candidates.
    if not normalized:
        return result("no_match", "no_candidates")

    # R-3: invalid scores fail closed.
    if not all(validate_score(c.score) for c in normalized):
        return result("uncertain", "invalid_score", review_required=True)

    ordered = sorted(normalized, key=lambda c: c.score, reverse=True)
    s1 = float(ordered[0].score)
    s2 = float(ordered[1].score) if len(ordered) > 1 else None
    margin_observed = (s1 - s2) if s2 is not None else None
    best_id = ordered[0].identity_id

    # R-4: below threshold.
    if s1 < config.threshold - EPS:
        return result(
            "no_match",
            "below_threshold",
            candidate_identity_id=best_id,
            top_score=s1,
            second_score=s2,
            margin_observed=margin_observed,
        )

    # R-5: evidence conflict inside this observation (checked before match).
    if evidence_conflict:
        return result(
            "uncertain",
            "evidence_conflict",
            candidate_identity_id=best_id,
            top_score=s1,
            second_score=s2,
            margin_observed=margin_observed,
            review_required=True,
        )

    # R-6: at/above threshold but margin insufficient or no second candidate.
    if s2 is None:
        return result(
            "uncertain",
            "single_candidate_insufficient_margin",
            candidate_identity_id=best_id,
            top_score=s1,
            second_score=s2,
            margin_observed=margin_observed,
            review_required=True,
        )
    if (s1 - s2) < config.margin - EPS:
        return result(
            "uncertain",
            "close_candidates",
            candidate_identity_id=best_id,
            top_score=s1,
            second_score=s2,
            margin_observed=margin_observed,
            review_required=True,
        )

    # R-7: clears threshold and margin.
    if quality_state == "low_quality":
        if config.low_quality_mode == "uncertain":
            return result(
                "uncertain",
                "low_quality_match",
                candidate_identity_id=best_id,
                top_score=s1,
                second_score=s2,
                margin_observed=margin_observed,
                quality_warning=True,
                review_required=True,
            )
        return result(
            "match",
            "low_quality_match",
            candidate_identity_id=best_id,
            top_score=s1,
            second_score=s2,
            margin_observed=margin_observed,
            quality_warning=True,
            review_required=True,
        )
    return result(
        "match",
        "clears_threshold_and_margin",
        candidate_identity_id=best_id,
        top_score=s1,
        second_score=s2,
        margin_observed=margin_observed,
    )


class UncalibratedPolicy:
    """Decision policy used while thresholds are null.

    Never emits MATCH: every score-passing observation is UNCERTAIN with reason
    'uncalibrated' (docs/07 section 6 step 7; AGENTS.md §11).
    """

    threshold: float | None = None
    margin: float | None = None
    calibration_id: str | None = None

    def evaluate(
        self,
        observation_id: str,
        quality_state: str,
        candidates: list[Candidate] | list[tuple[str, float]],
        *,
        evidence_conflict: bool = False,
        model_version: str | None = None,
    ) -> DecisionResult:
        if quality_state == "insufficient":
            return DecisionResult(
                observation_id=observation_id,
                primary_outcome="insufficient_quality",
                reason_code="low_quality_input",
                model_version=model_version,
                quality_state=quality_state,
                review_required=True,
            )
        normalized: list[Candidate] = [
            c if isinstance(c, Candidate) else Candidate(identity_id=c[0], score=c[1])
            for c in candidates
        ]
        valid = [c for c in normalized if validate_score(c.score)]
        valid.sort(key=lambda c: c.score, reverse=True)
        top = valid[0] if valid else None
        second = valid[1] if len(valid) > 1 else None
        return DecisionResult(
            observation_id=observation_id,
            primary_outcome="uncertain",
            reason_code="uncalibrated",
            candidate_identity_id=top.identity_id if top else None,
            top_score=float(top.score) if top else None,
            second_score=float(second.score) if second else None,
            margin_observed=(float(top.score) - float(second.score)) if top and second else None,
            model_version=model_version,
            quality_state=quality_state,
            review_required=True,
        )
