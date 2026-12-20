"""Unit tests for evaluation helpers (no real face data or model weights needed)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from idem.common.types import FaceDetection
from idem.detection_quality.base import QualityProfile
from idem.evaluation.degradations import EVAL_DEGRADATIONS, perspective
from idem.evaluation.face_runner import load_attributes, load_identity_map, process_image
from idem.evaluation.metrics import dir_at_far
from idem.evaluation.report_writer import percentile_stats, score_histogram_svg, svg_xy_plot
from idem.evaluation.splits import make_splits, split_hash


def test_svg_plots_are_valid_xml() -> None:
    plot = svg_xy_plot(
        "ROC & test",
        "FMR",
        "1 - FNMR",
        [{"name": "quality-passing", "points": [(0.0, 0.0), (1.0, 1.0)]}],
    )
    root = ET.fromstring(plot)
    assert root.tag.endswith("svg")
    texts = [el for el in root.iter() if el.tag.endswith("text")]
    assert any(el.text == "ROC & test" and el.attrib.get("font-size") == "15" for el in texts)
    histogram = score_histogram_svg([0.1, 0.2], [0.8, 0.9], 0.5)
    ET.fromstring(histogram)


def test_dir_at_far_requires_correct_top1() -> None:
    rows = [
        {"identity": "a", "best_identity": "a", "best_score": 0.9},
        {"identity": "b", "best_identity": "a", "best_score": 0.95},
    ]
    result = dir_at_far(rows, unknown_best_scores=[0.1, 0.2], targets=(1e-3,))
    block = result["dir@far=0.001"]
    # Only the first probe has the right top-1 identity.
    assert block["dir"] == 0.5


def test_identity_and_attribute_loaders(tmp_path: Path) -> None:
    ids = tmp_path / "ids.txt"
    ids.write_text("000001.jpg 100\r\n000002.jpg 200\r\n", encoding="utf-8")
    assert load_identity_map(ids) == {"000001.jpg": "100", "000002.jpg": "200"}
    attrs = tmp_path / "attrs.csv"
    attrs.write_text("image_id,Male,Smiling\n000001.jpg,1,-1\n000002.jpg,-1,1\n", encoding="utf-8")
    rows, names = load_attributes(attrs)
    assert names == ["Male", "Smiling"]
    assert rows["000001.jpg"] == {"Male": True, "Smiling": False}
    assert rows["000002.jpg"] == {"Male": False, "Smiling": True}


def test_degradation_slices_return_same_shape() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    for name in EVAL_DEGRADATIONS:
        fn = EVAL_DEGRADATIONS[name]
        out = fn(image)  # type: ignore[operator]
        assert out.shape == image.shape, name
        assert out.dtype == np.uint8, name
    assert np.array_equal(perspective(image), perspective(image))


def test_splits_are_identity_disjoint_and_deterministic() -> None:
    identities = [f"person-{i}" for i in range(100)]
    first = make_splits(identities, seed=7)
    second = make_splits(identities, seed=7)
    assert first == second
    assert split_hash(first) == split_hash(second)
    assert set(first) == set(identities)
    assert set(first.values()) <= {"train", "val", "test"}
    assert len(identities) == sum(list(first.values()).count(s) for s in ("train", "val", "test"))


def test_percentile_stats_ignores_nan() -> None:
    stats = percentile_stats([1.0, 2.0, np.nan, 3.0])
    assert stats["n"] == 3
    assert stats["p50"] == 2.0
    assert percentile_stats([])["n"] == 0


class _FakeDetector:
    def __init__(self, landmarks: list[tuple[float, float]]) -> None:
        self.landmarks = landmarks

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        return [
            FaceDetection(
                bbox=(8.0, 8.0, 48.0, 48.0),
                landmarks=self.landmarks,
                confidence=0.99,
            )
        ]


class _FakeGate:
    def assess(self, image: np.ndarray, det: FaceDetection, profile: Any) -> Any:
        return type(
            "Quality",
            (),
            {"state": "usable", "score": 0.9, "issues": [], "passed_gate": True},
        )()


class _FakeEmbedder:
    def embed(self, aligned: np.ndarray) -> np.ndarray:
        return np.ones((1, 4), dtype=np.float32)


class _BrokenEmbedder:
    def embed(self, aligned: np.ndarray) -> np.ndarray:
        raise RuntimeError("embedding backend failed")


def _profile() -> QualityProfile:
    return QualityProfile(
        name="camera",
        min_face_px=1.0,
        max_yaw=45.0,
        max_pitch=30.0,
        blur_floor=1.0,
        min_score=0.0,
        low_quality_floor=0.0,
    )


def _write_test_image(path: Path) -> None:
    image = np.full((64, 64, 3), 128, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_process_image_isolates_alignment_error(tmp_path: Path) -> None:
    image_path = tmp_path / "face.png"
    _write_test_image(image_path)
    record = process_image(
        "img1",
        "person1",
        image_path,
        detector=_FakeDetector([(1.0, 1.0)] * 4),  # type: ignore[arg-type]
        gate=_FakeGate(),  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        profile=_profile(),
    )
    assert record["detected"] is True
    assert record["quality_state"] == "alignment_error"
    assert record["embedding"] is None
    assert "alignment_error" in record["issues"]
    assert record["error"].startswith("alignment_error")


def test_process_image_isolates_linalg_alignment_error(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "face.png"
    _write_test_image(image_path)
    landmarks = [(8.0, 8.0), (48.0, 8.0), (28.0, 28.0), (12.0, 48.0), (44.0, 48.0)]

    def fail_alignment(*args: object, **kwargs: object) -> np.ndarray:
        raise np.linalg.LinAlgError("svd did not converge")

    monkeypatch.setattr("idem.evaluation.face_runner.align_face", fail_alignment)
    record = process_image(
        "img-linalg",
        "person1",
        image_path,
        detector=_FakeDetector(landmarks),  # type: ignore[arg-type]
        gate=_FakeGate(),  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        profile=_profile(),
    )
    assert record["quality_state"] == "alignment_error"
    assert record["embedding"] is None
    assert record["error"].startswith("alignment_error")


def test_process_image_isolates_embedding_error(tmp_path: Path) -> None:
    image_path = tmp_path / "face.png"
    _write_test_image(image_path)
    landmarks = [(8.0, 8.0), (48.0, 8.0), (28.0, 28.0), (12.0, 48.0), (44.0, 48.0)]
    record = process_image(
        "img2",
        "person1",
        image_path,
        detector=_FakeDetector(landmarks),  # type: ignore[arg-type]
        gate=_FakeGate(),  # type: ignore[arg-type]
        embedder=_BrokenEmbedder(),  # type: ignore[arg-type]
        profile=_profile(),
    )
    assert record["detected"] is True
    assert record["quality_state"] == "embedding_error"
    assert record["embedding"] is None
    assert record["error"].startswith("embedding_error")
