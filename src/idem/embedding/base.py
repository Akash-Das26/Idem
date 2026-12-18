"""Embedder interface and helpers. Embeddings are L2-normalized float32."""

from __future__ import annotations

from typing import Protocol

import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm < 1e-12 or not np.isfinite(norm):
            raise ValueError("cannot normalize zero or non-finite embedding")
        single: np.ndarray = (arr / norm).astype(np.float32)
        return single
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms < 1e-12) or not np.all(np.isfinite(norms)):
        raise ValueError("cannot normalize zero or non-finite embeddings")
    batch: np.ndarray = (arr / norms).astype(np.float32)
    return batch


class Embedder(Protocol):
    version: str
    dim: int

    def embed(self, aligned_crops: np.ndarray) -> np.ndarray: ...
