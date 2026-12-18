"""Alignment tests: similarity transform and 112x112 crop."""

from __future__ import annotations

import numpy as np

from idem.alignment.align import DST_POINTS, OUTPUT_SIZE, align_face, similarity_transform


def test_similarity_transform_maps_landmarks():
    src = DST_POINTS * 2.0 + np.array([10.0, 20.0])
    matrix = similarity_transform(src)
    mapped = (matrix[:, :2] @ src.T).T + matrix[:, 2]
    assert np.allclose(mapped, DST_POINTS, atol=1e-6)


def test_align_face_shape_and_determinism():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    landmarks = [(100.0, 90.0), (180.0, 90.0), (140.0, 130.0), (110.0, 170.0), (170.0, 170.0)]
    crop1 = align_face(img, landmarks)
    crop2 = align_face(img, landmarks)
    assert crop1.shape == (OUTPUT_SIZE, OUTPUT_SIZE, 3)
    assert np.array_equal(crop1, crop2)


def test_degenerate_landmarks_raise():
    same = [(10.0, 10.0)] * 5
    try:
        similarity_transform(np.asarray(same))
    except ValueError:
        return
    raise AssertionError("expected ValueError for degenerate landmarks")
