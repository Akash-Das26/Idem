"""Stub embedder: deterministic placeholder vectors marked stub-0.0.0 ("not evidence")."""

from __future__ import annotations

import hashlib

import numpy as np

from idem.detection_quality.base import as_bgr
from idem.embedding.base import l2_normalize


class StubEmbedder:
    version = "stub-0.0.0"

    def __init__(self, dim: int = 128) -> None:
        self.dim = int(dim)

    def embed(self, aligned_crops: np.ndarray) -> np.ndarray:
        arr = np.asarray(aligned_crops)
        if arr.ndim == 3:
            batch = [arr]
        elif arr.ndim == 4:
            batch = [arr[i] for i in range(arr.shape[0])]
        else:
            raise ValueError("aligned_crops must be (H, W, 3) or (N, H, W, 3)")
        if not batch:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = []
        for crop in batch:
            img = as_bgr(crop)
            digest = hashlib.sha256(img.tobytes()).digest()
            seed = int.from_bytes(digest[:8], "little")
            rng = np.random.default_rng(seed)
            vectors.append(rng.standard_normal(self.dim).astype(np.float32))
        return l2_normalize(np.stack(vectors))
