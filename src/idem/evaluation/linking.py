"""Cross-source linking evaluation helpers (Phase 4).

Reports false links, missed links, the non-transitive rule, time-window checks
and link provenance. A threshold fitted on CelebA stills is a development value
only and is not evidence of cross-camera performance.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any


def _validate_scores(scores: list[float], name: str) -> None:
    if not scores:
        raise ValueError(f"need {name} scores")
    for score in scores:
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            raise ValueError(f"{name} score is not a number")
        if not math.isfinite(score) or not (-1.0 <= float(score) <= 1.0):
            raise ValueError(f"{name} score must be finite and in [-1, 1]")


def evaluate_link_threshold(
    genuine_link_scores: list[float],
    impostor_link_scores: list[float],
    *,
    t_link: float,
) -> dict[str, Any]:
    """Count false links and missed links at a chosen t_link."""
    _validate_scores(genuine_link_scores, "genuine link")
    _validate_scores(impostor_link_scores, "impostor link")
    if not math.isfinite(t_link) or not (-1.0 <= t_link <= 1.0):
        raise ValueError("t_link must be finite and in [-1, 1]")
    false_links = sum(1 for score in impostor_link_scores if score >= t_link)
    missed_links = sum(1 for score in genuine_link_scores if score < t_link)
    true_links = len(genuine_link_scores) - missed_links
    true_non_links = len(impostor_link_scores) - false_links
    n_genuine = len(genuine_link_scores)
    n_impostor = len(impostor_link_scores)
    return {
        "t_link": t_link,
        "n_genuine_link_pairs": n_genuine,
        "n_impostor_link_pairs": n_impostor,
        "true_links": true_links,
        "false_links": false_links,
        "missed_links": missed_links,
        "true_non_links": true_non_links,
        "false_link_rate": false_links / n_impostor,
        "missed_link_rate": missed_links / n_genuine,
        "precision": true_links / (true_links + false_links)
        if (true_links + false_links)
        else None,
        "recall": true_links / n_genuine,
    }


def _link_key(link: Mapping[str, Any]) -> tuple[str, str, str, str]:
    try:
        return (
            str(link["source_id"]),
            str(link["track_id"]),
            str(link["linked_source_id"]),
            str(link["linked_track_id"]),
        )
    except KeyError as exc:
        raise ValueError(f"link record is missing field: {exc.args[0]}") from exc


def summarize_link_events(
    links: Iterable[Mapping[str, Any]],
    expected_links: Iterable[tuple[str, str, str, str]],
    *,
    window_s: float,
) -> dict[str, Any]:
    """Summarize pipeline link records against expected true track pairs.

    Each pair is ``(source_id, track_id, linked_source_id, linked_track_id)``.
    Also checks that every emitted link is marked non-transitive and stays
    inside the configured time window.
    """
    if not math.isfinite(window_s) or window_s <= 0:
        raise ValueError("window_s must be finite and > 0")
    expected_set = set(expected_links)
    observed_list = list(links)
    observed_keys = [_link_key(link) for link in observed_list]
    observed_set = set(observed_keys)
    true_keys = [key for key in observed_keys if key in expected_set]
    false_keys = [key for key in observed_keys if key not in expected_set]
    missed_keys = sorted(expected_set - observed_set)
    within_window = all(
        float(link.get("time_delta_s", 0.0)) <= window_s + 1e-9 for link in observed_list
    )
    return {
        "observed_links": len(observed_list),
        "expected_links": len(expected_set),
        "true_links": len(true_keys),
        "false_links": len(false_keys),
        "missed_links": len(missed_keys),
        "precision": len(true_keys) / len(observed_list) if observed_list else None,
        "recall": len(true_keys) / len(expected_set) if expected_set else None,
        "non_transitive": all(link.get("transitive") is False for link in observed_list),
        "within_time_window": within_window,
        "false_link_keys": false_keys,
        "missed_link_keys": missed_keys,
    }
