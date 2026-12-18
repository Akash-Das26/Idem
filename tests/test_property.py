"""Property tests: normalization, cosine symmetry, threshold monotonicity."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from idem.embedding.base import l2_normalize
from idem.evaluation.metrics import fmr_at
from idem.matching.matcher import cosine_similarity


@given(st.lists(st.floats(min_value=-10, max_value=10, allow_nan=False), min_size=2, max_size=32))
@settings(max_examples=100, deadline=None)
def test_normalization_unit_norm(values):
    arr = np.asarray(values, dtype=np.float32)
    if float(np.linalg.norm(arr)) < 1e-6:
        return
    assert abs(float(np.linalg.norm(l2_normalize(arr))) - 1.0) < 1e-4


@given(
    st.lists(
        st.floats(min_value=-5, max_value=5, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=16,
    ),
    st.lists(
        st.floats(min_value=-5, max_value=5, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=16,
    ),
)
@settings(max_examples=100, deadline=None)
def test_cosine_symmetry(a, b):
    if len(a) != len(b):
        return
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    if float(np.linalg.norm(va)) < 1e-5 or float(np.linalg.norm(vb)) < 1e-5:
        return
    assert abs(cosine_similarity(va, vb) - cosine_similarity(vb, va)) < 1e-5


def test_fmr_monotonic_in_threshold():
    scores = [0.1, 0.2, 0.55, 0.7, 0.9, 0.99]
    thresholds = sorted(scores + [1.0])
    rates = [fmr_at(scores, t) for t in thresholds]
    assert all(rates[i] >= rates[i + 1] for i in range(len(rates) - 1))
