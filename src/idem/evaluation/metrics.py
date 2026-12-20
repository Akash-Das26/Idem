"""Evaluation metrics: FMR/FNMR, ROC/DET, rank-k, DIR@FAR, bootstrap CI, decisions, anomalies."""

from __future__ import annotations

import random
from typing import Any

import numpy as np

EPS = 1e-9


def fmr_at(impostor_scores: list[float], threshold: float) -> float:
    if not impostor_scores:
        return 0.0
    return sum(1 for s in impostor_scores if s >= threshold - EPS) / len(impostor_scores)


def fnmr_at(genuine_scores: list[float], threshold: float) -> float:
    if not genuine_scores:
        return 0.0
    return sum(1 for s in genuine_scores if s < threshold - EPS) / len(genuine_scores)


def roc_points(genuine_scores: list[float], impostor_scores: list[float]) -> list[dict[str, float]]:
    """ROC/DET points over all candidate thresholds (descending)."""
    thresholds = sorted(set(genuine_scores) | set(impostor_scores), reverse=True)
    candidates = [1.0001] + thresholds
    points = []
    for t in candidates:
        fmr = fmr_at(impostor_scores, t)
        fnmr = fnmr_at(genuine_scores, t)
        points.append({"threshold": t, "fmr": fmr, "fnmr": fnmr, "tpr": 1.0 - fnmr})
    return points


def threshold_at_fmr(
    genuine_scores: list[float], impostor_scores: list[float], target_fmr: float
) -> dict[str, float]:
    """Pick the threshold meeting FMR <= target with the highest TPR."""
    points = roc_points(genuine_scores, impostor_scores)
    feasible = [p for p in points if p["fmr"] <= target_fmr + 1e-12]
    if not feasible:
        return {"threshold": 1.0001, "fmr": 0.0, "fnmr": 1.0, "tpr": 0.0}
    best = max(feasible, key=lambda p: (p["tpr"], p["threshold"]))
    return best


def bootstrap_rate_ci(
    flags_by_group: dict[str, list[bool]],
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Identity-clustered bootstrap CI for a rate."""
    groups = list(flags_by_group.values())
    if not groups:
        return (0.0, 0.0)
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(n_boot):
        total = 0
        hits = 0
        for _ in range(len(groups)):
            sample = groups[rng.randrange(len(groups))]
            total += len(sample)
            hits += sum(1 for f in sample if f)
        estimates.append(hits / total if total else 0.0)
    estimates.sort()
    lo = estimates[int((alpha / 2) * (len(estimates) - 1))]
    hi = estimates[int((1 - alpha / 2) * (len(estimates) - 1))]
    return (round(lo, 6), round(hi, 6))


def fmr_fnmr_with_ci(
    genuine: list[dict[str, Any]],
    impostor: list[dict[str, Any]],
    threshold: float,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """genuine/impostor rows need 'score' and 'identity_a' (impostor group key)."""
    g_scores = [row["score"] for row in genuine]
    i_scores = [row["score"] for row in impostor]
    g_groups: dict[str, list[bool]] = {}
    for row in genuine:
        g_groups.setdefault(row.get("identity_a", "unknown"), []).append(
            row["score"] < threshold - EPS
        )
    i_groups: dict[str, list[bool]] = {}
    for row in impostor:
        i_groups.setdefault(row.get("identity_a", "unknown"), []).append(
            row["score"] >= threshold - EPS
        )
    return {
        "threshold": threshold,
        "fmr": fmr_at(i_scores, threshold),
        "fmr_ci": bootstrap_rate_ci(i_groups, n_boot=n_boot, seed=seed),
        "fnmr": fnmr_at(g_scores, threshold),
        "fnmr_ci": bootstrap_rate_ci(g_groups, n_boot=n_boot, seed=seed + 1),
        "n_genuine_pairs": len(genuine),
        "n_impostor_pairs": len(impostor),
        "n_genuine_identities": len(g_groups),
        "n_impostor_identities": len(i_groups),
    }


def rank_k_accuracy(
    probes: list[dict[str, Any]], k_values: tuple[int, ...] = (1, 5)
) -> dict[str, Any]:
    """probes: [{'identity': id, 'ranked': [identity ids in order]}]."""
    total = len(probes)
    out: dict[str, Any] = {"n_probes": total}
    for k in k_values:
        hits = sum(1 for p in probes if p["identity"] in p["ranked"][:k])
        out[f"rank_{k}"] = hits / total if total else 0.0
    return out


def _genuine_row(row: Any) -> tuple[str | None, str | None, float]:
    """Normalize a genuine probe row to (true_identity, best_identity, best_score).

    Legacy tuples ``(true_identity, best_score)`` assume the top-1 identity is the
    true identity. Dict rows must give ``identity``, ``best_identity`` and
    ``best_score`` so that a wrong top-1 is counted as an error.
    """
    if isinstance(row, dict):
        return (
            row.get("identity"),
            row.get("best_identity"),
            float(row["best_score"]),
        )
    ident, score = row
    return (ident, ident, float(score))


def dir_at_far(
    genuine_best: list[dict[str, Any]] | list[tuple[str | None, float]],
    unknown_best_scores: list[float],
    targets: tuple[float, ...] = (1e-2, 1e-3),
) -> dict[str, Any]:
    """Open-set DIR@FAR (detection and identification rate at a false alarm rate).

    A genuine probe counts only when its top-1 candidate is the true identity and
    its score is at/above the threshold. Unknown probes are identities not in the
    gallery; their top-1 scores set the FAR.
    """
    rows = [_genuine_row(row) for row in genuine_best]
    out: dict[str, Any] = {}
    for target in targets:
        thresholds = sorted({s for _, _, s in rows} | set(unknown_best_scores), reverse=True)
        best_t = 1.0001
        best_dir = 0.0
        for t in thresholds:
            far = (
                sum(1 for s in unknown_best_scores if s >= t - EPS) / len(unknown_best_scores)
                if unknown_best_scores
                else 0.0
            )
            if far > target + 1e-12:
                continue
            correct = sum(
                1 for truth, best, s in rows if truth is not None and best == truth and s >= t - EPS
            )
            dir_val = correct / len(rows) if rows else 0.0
            if dir_val >= best_dir:
                best_dir = dir_val
                best_t = t
        out[f"dir@far={target:g}"] = {"dir": best_dir, "threshold": best_t}
    return out


def decision_summary(states: list[str]) -> dict[str, float]:
    total = len(states)
    if total == 0:
        return {"total": 0}
    counts = {
        s: states.count(s) for s in ("match", "no_match", "uncertain", "insufficient_quality")
    }
    quality_passing = total - counts["insufficient_quality"]
    return {
        "total": float(total),
        **{k: float(v) for k, v in counts.items()},
        "coverage": (counts["match"] + counts["no_match"]) / total,
        "uncertain_rate_quality_passing": (
            counts["uncertain"] / quality_passing if quality_passing else 0.0
        ),
        "insufficient_quality_rate": counts["insufficient_quality"] / total,
    }


def decision_proportions(outcomes: list[str]) -> dict[str, Any]:
    """Proportions of the four primary outcomes (match/no_match/uncertain/inexistent)."""
    total = len(outcomes)
    labels = ("match", "no_match", "uncertain", "insufficient_quality")
    counts = {label: outcomes.count(label) for label in labels}
    return {
        "total": total,
        "counts": counts,
        "proportions": {label: (counts[label] / total if total else 0.0) for label in labels},
    }


def anomaly_metrics(
    predicted: list[dict[str, Any]], expected: list[dict[str, Any]]
) -> dict[str, Any]:
    """Match by rule_id and overlapping observation_ids, one-to-one."""
    used_expected: set[int] = set()
    matched = 0
    false_alerts = 0
    for pred in predicted:
        pred_obs = set(pred.get("observation_ids", []))
        found = False
        for index, exp in enumerate(expected):
            if index in used_expected:
                continue
            if exp.get("rule_id") == pred.get("rule_id") and pred_obs & set(
                exp.get("observation_ids", [])
            ):
                used_expected.add(index)
                matched += 1
                found = True
                break
        if not found:
            false_alerts += 1
    recall = matched / len(expected) if expected else 0.0
    return {
        "expected": len(expected),
        "predicted": len(predicted),
        "matched": matched,
        "recall": recall,
        "false_alerts": false_alerts,
        "false_alert_rate": (false_alerts / len(predicted) if predicted else 0.0),
    }


def cosine_scores(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    result: np.ndarray = a @ b.T
    return result
