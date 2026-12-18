"""Decision policy tests: TC-01..TC-21, config errors, property invariants."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from idem.common.decision import (
    Candidate,
    PolicyConfig,
    UncalibratedPolicy,
    evaluate_policy,
)
from idem.common.errors import ConfigError

CFG = PolicyConfig(threshold=0.80, margin=0.10, calibration_id="test-cal", dataset_hash="abc")


def run(quality: str, scores: list[float], cfg: PolicyConfig = CFG, conflict: bool = False):
    candidates = [(f"id-{i}", s) for i, s in enumerate(scores)]
    return evaluate_policy("obs-1", quality, candidates, cfg, evidence_conflict=conflict)


@pytest.mark.parametrize(
    ("quality", "scores", "threshold", "margin", "outcome", "reason"),
    [
        ("usable", [0.90, 0.60], 0.80, 0.10, "match", "clears_threshold_and_margin"),
        ("usable", [0.70, 0.61], 0.80, 0.10, "no_match", "below_threshold"),
        ("usable", [0.85, 0.82], 0.80, 0.10, "uncertain", "close_candidates"),
        ("usable", [0.85, 0.85], 0.80, 0.10, "uncertain", "close_candidates"),
        ("insufficient", [0.99, 0.10], 0.80, 0.10, "insufficient_quality", "low_quality_input"),
        ("usable", [], 0.80, 0.10, "no_match", "no_candidates"),
        ("usable", [0.90, 0.80], 0.80, 0.10, "match", "clears_threshold_and_margin"),
        ("usable", [0.85, 0.751], 0.80, 0.10, "uncertain", "close_candidates"),
        ("usable", [0.95], 0.80, 0.10, "uncertain", "single_candidate_insufficient_margin"),
        ("low_quality", [0.90, 0.60], 0.80, 0.10, "match", "low_quality_match"),
        ("usable", [0.79, 0.30], 0.80, 0.10, "no_match", "below_threshold"),
        ("usable", [0.90, 0.60, 0.59], 0.80, 0.10, "match", "clears_threshold_and_margin"),
        ("insufficient", [], 0.80, 0.10, "insufficient_quality", "low_quality_input"),
        ("usable", [0.80, 0.50], 0.80, 0.10, "match", "clears_threshold_and_margin"),
        ("usable", [0.70, 0.60], 0.70, 0.10, "match", "clears_threshold_and_margin"),
        ("usable", [0.80, 0.700001], 0.80, 0.10, "uncertain", "close_candidates"),
        ("usable", [math.nan, 0.10], 0.80, 0.10, "uncertain", "invalid_score"),
        ("usable", [math.inf, 0.10], 0.80, 0.10, "uncertain", "invalid_score"),
        ("usable", [1.5, 0.10], 0.80, 0.10, "uncertain", "invalid_score"),
    ],
)
def test_decision_cases(quality, scores, threshold, margin, outcome, reason):
    cfg = PolicyConfig(threshold=threshold, margin=margin, calibration_id="c", dataset_hash="d")
    result = run(quality, scores, cfg)
    assert result.primary_outcome == outcome
    assert result.reason_code == reason


def test_tc11_evidence_conflict_before_match():
    result = run("usable", [0.90, 0.60], conflict=True)
    assert result.primary_outcome == "uncertain"
    assert result.reason_code == "evidence_conflict"


def test_low_quality_match_has_warning_and_review():
    result = run("low_quality", [0.90, 0.60])
    assert result.primary_outcome == "match"
    assert result.quality_warning is True
    assert result.review_required is True


def test_low_quality_option_b_downgrades():
    cfg = PolicyConfig(
        threshold=0.80,
        margin=0.10,
        calibration_id="c",
        dataset_hash="d",
        low_quality_mode="uncertain",
    )
    result = run("low_quality", [0.90, 0.60], cfg)
    assert result.primary_outcome == "uncertain"
    assert result.reason_code == "low_quality_match"


def test_tc14_missing_config_raises():
    with pytest.raises(ConfigError) as exc:
        PolicyConfig.from_mapping(None)
    assert exc.value.reason == "config_missing"
    with pytest.raises(ConfigError) as exc2:
        PolicyConfig.from_mapping({"threshold": 0.8, "margin": 0.1})
    assert exc2.value.reason == "config_missing"


@pytest.mark.parametrize(
    "mapping",
    [
        {"threshold": math.nan, "margin": 0.1, "calibration_id": "c", "dataset_hash": "d"},
        {"threshold": 1.5, "margin": 0.1, "calibration_id": "c", "dataset_hash": "d"},
        {"threshold": 0.8, "margin": -0.1, "calibration_id": "c", "dataset_hash": "d"},
        {"threshold": 0.8, "margin": 0.1, "calibration_id": "", "dataset_hash": "d"},
        {"threshold": 0.8, "margin": 0.1, "calibration_id": "c", "dataset_hash": ""},
    ],
)
def test_invalid_config_raises(mapping):
    with pytest.raises(ConfigError) as exc:
        PolicyConfig.from_mapping(mapping)
    assert exc.value.reason == "config_invalid"


def test_uncalibrated_never_matches():
    policy = UncalibratedPolicy()
    result = policy.evaluate("obs-1", "usable", [("a", 0.99), ("b", 0.10)])
    assert result.primary_outcome == "uncertain"
    assert result.reason_code == "uncalibrated"


@given(
    s1=st.floats(min_value=-1, max_value=1, allow_nan=False),
    s2=st.floats(min_value=-1, max_value=1, allow_nan=False),
    threshold=st.floats(min_value=-1, max_value=1, allow_nan=False),
    margin=st.floats(min_value=0, max_value=2, allow_nan=False),
)
@settings(max_examples=200, deadline=None)
def test_never_match_without_margin(s1, s2, threshold, margin):
    cfg = PolicyConfig(threshold=threshold, margin=margin, calibration_id="c", dataset_hash="d")
    result = evaluate_policy("obs", "usable", [Candidate("a", s1), Candidate("b", s2)], cfg)
    if result.primary_outcome == "match":
        assert result.top_score is not None and result.second_score is not None
        assert result.top_score >= threshold - 1e-9
        assert result.top_score - result.second_score >= margin - 1e-9
