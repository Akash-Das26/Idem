"""SFace embedder (OpenCV Zoo ONNX) on ONNX Runtime CPU.

Input: aligned BGR 112x112 crop. Preprocess matches OpenCV FaceRecognizerSF:
swap BGR->RGB, scale 1.0, mean 0, NCHW float32. Output: 128-d, L2-normalized.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from idem.common.errors import ModelMissingError
from idem.detection_quality.base import as_bgr
from idem.embedding.base import l2_normalize


class SFaceEmbedder:
    def __init__(
        self,
        model_path: str | Path,
        dim: int = 128,
        ort_threads: int = 2,
        version: str = "sface-2021dec@0ba9fbfa",
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise ModelMissingError(f"embedder model missing: {path}. Run scripts/fetch_models.py")
        self.version = version
        self.dim = int(dim)
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(ort_threads)
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        img = as_bgr(crop)
        if img.shape[0] != 112 or img.shape[1] != 112:
            img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])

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
            blob = self._preprocess(crop)
            out = self._session.run(None, {self._input_name: blob})[0]
            vectors.append(out.reshape(-1))
        stacked = np.stack(vectors).astype(np.float32)
        if stacked.shape[1] != self.dim:
            raise ValueError(f"embedder returned dim {stacked.shape[1]}, expected {self.dim}")
        return l2_normalize(stacked)
