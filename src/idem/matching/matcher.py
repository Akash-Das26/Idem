"""Cosine similarity and candidate ranking. Similarity is not a probability."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from idem.common.decision import Candidate


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.shape != vb.shape:
        raise ValueError("embedding dimensions differ")
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        raise ValueError("cannot compare zero embeddings")
    return float(np.dot(va, vb) / (na * nb))


def cosine_matrix(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim == 1:
        m = m.reshape(1, -1)
    if m.shape[1] != q.shape[0]:
        raise ValueError("embedding dimensions differ")
    qn = q / max(float(np.linalg.norm(q)), 1e-12)
    mn = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    result: np.ndarray = (mn @ qn).astype(np.float32)
    return result


def rank_candidates(scores: dict[str, float], k: int = 5) -> list[Candidate]:
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [Candidate(identity_id=ident, score=float(score)) for ident, score in ordered[:k]]


class Matcher(Protocol):
    def search(self, query: np.ndarray, k: int) -> list[Candidate]: ...
