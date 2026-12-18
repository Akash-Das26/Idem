"""YuNet face detector (OpenCV Zoo ONNX) on ONNX Runtime CPU.

Detector logic mirrors OpenCV's FaceDetectorYN post-process:
score = sqrt(clamp(cls)*clamp(obj)), boxes and 5 landmarks decoded per stride.
The pinned 2023mar model has a fixed 640x640 input; frames are resized to that
size and boxes/landmarks are mapped back to the source frame coordinates.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from idem.common.errors import ModelMissingError
from idem.common.types import FaceDetection
from idem.detection_quality.base import as_bgr

_STRIDES = (8, 16, 32)


class YuNetDetector:
    def __init__(
        self,
        model_path: str | Path,
        input_size: tuple[int, int] = (640, 640),
        conf_min: float = 0.6,
        nms_iou: float = 0.3,
        max_faces: int = 10,
        ort_threads: int = 2,
        version: str = "yunet-2023mar@8f2383e4",
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise ModelMissingError(f"detector model missing: {path}. Run scripts/fetch_models.py")
        self.version = version
        self.input_w, self.input_h = int(input_size[0]), int(input_size[1])
        self.conf_min = float(conf_min)
        self.nms_iou = float(nms_iou)
        self.max_faces = int(max_faces)
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(ort_threads)
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        img = as_bgr(frame)
        resized = cv2.resize(img, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        blob = resized.astype(np.float32).transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(blob)

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        img = as_bgr(frame)
        orig_h, orig_w = img.shape[:2]
        blob = self._preprocess(img)
        outputs = self._session.run(None, {self._input_name: blob})
        names = [o.name for o in self._session.get_outputs()]
        by_name = {name: outputs[i] for i, name in enumerate(names)}

        candidates: list[FaceDetection] = []
        for stride in _STRIDES:
            cols = self.input_w // stride
            rows = self.input_h // stride
            cls = np.clip(by_name[f"cls_{stride}"][0].reshape(rows, cols), 0.0, 1.0)
            obj = np.clip(by_name[f"obj_{stride}"][0].reshape(rows, cols), 0.0, 1.0)
            bbox = by_name[f"bbox_{stride}"][0].reshape(rows, cols, 4)
            kps = by_name[f"kps_{stride}"][0].reshape(rows, cols, 10)
            scores = np.sqrt(cls * obj)
            rr, cc = np.where(scores >= self.conf_min)
            for r, c in zip(rr.tolist(), cc.tolist(), strict=True):
                score = float(scores[r, c])
                cx = (c + float(bbox[r, c, 0])) * stride
                cy = (r + float(bbox[r, c, 1])) * stride
                bw = float(np.exp(float(bbox[r, c, 2]))) * stride
                bh = float(np.exp(float(bbox[r, c, 3]))) * stride
                x1, y1 = cx - bw / 2.0, cy - bh / 2.0
                landmarks = []
                for n in range(5):
                    lx = (float(kps[r, c, 2 * n]) + c) * stride
                    ly = (float(kps[r, c, 2 * n + 1]) + r) * stride
                    landmarks.append(
                        (
                            max(0.0, min(orig_w - 1.0, lx * orig_w / self.input_w)),
                            max(0.0, min(orig_h - 1.0, ly * orig_h / self.input_h)),
                        )
                    )
                sx = orig_w / self.input_w
                sy = orig_h / self.input_h
                bx = max(0.0, x1 * sx)
                by = max(0.0, y1 * sy)
                bw_s = min(orig_w - bx, bw * sx)
                bh_s = min(orig_h - by, bh * sy)
                if bw_s <= 0 or bh_s <= 0:
                    continue
                candidates.append(
                    FaceDetection(bbox=(bx, by, bw_s, bh_s), landmarks=landmarks, confidence=score)
                )
        if not candidates:
            return []
        box_list = [[int(round(v)) for v in d.bbox] for d in candidates]
        score_list = [d.confidence for d in candidates]
        keep = cv2.dnn.NMSBoxes(box_list, score_list, 0.0, self.nms_iou)
        if len(keep) == 0:
            return []
        kept = [candidates[int(i)] for i in np.asarray(keep).reshape(-1)]
        kept.sort(key=lambda d: d.confidence, reverse=True)
        return kept[: self.max_faces]
