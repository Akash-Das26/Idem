"""Unit tests for evaluation helpers (no real face data or model weights needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from idem.evaluation.degradations import EVAL_DEGRADATIONS, perspective
from idem.evaluation.face_runner import load_attributes, load_identity_map
from idem.evaluation.metrics import dir_at_far
from idem.evaluation.report_writer import percentile_stats
from idem.evaluation.splits import make_splits, split_hash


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
