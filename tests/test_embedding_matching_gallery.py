"""Embedding, matching and gallery tests."""

from __future__ import annotations

import numpy as np
import pytest

from idem.embedding.base import l2_normalize
from idem.embedding.stub import StubEmbedder
from idem.gallery.memory import InMemoryGallery
from idem.matching.matcher import cosine_similarity, rank_candidates


def test_stub_embedder_is_normalized_and_deterministic():
    rng = np.random.default_rng(0)
    crop = rng.integers(0, 255, size=(112, 112, 3), dtype=np.uint8)
    embedder = StubEmbedder(dim=128)
    a = embedder.embed(crop[None, ...])
    b = embedder.embed(crop[None, ...])
    assert a.shape == (1, 128)
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a[0]), 1.0, atol=1e-5)


def test_l2_normalize_rejects_zero():
    with pytest.raises(ValueError):
        l2_normalize(np.zeros(4, dtype=np.float32))


def test_cosine_similarity_symmetry_and_bounds():
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(16), rng.standard_normal(16)
    assert np.isclose(cosine_similarity(a, b), cosine_similarity(b, a))
    assert -1.0001 <= cosine_similarity(a, b) <= 1.0001


def test_rank_candidates_orders_descending():
    ranked = rank_candidates({"a": 0.2, "b": 0.9, "c": 0.5}, k=2)
    assert [c.identity_id for c in ranked] == ["b", "c"]


def test_gallery_enroll_search_delete():
    gallery = InMemoryGallery()
    v1 = np.zeros(8, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(8, dtype=np.float32)
    v2[1] = 1.0
    gallery.enroll("alice", v1, actor="admin", model_version="m1", consent_recorded=True)
    gallery.enroll("bob", v2, actor="admin", model_version="m1", consent_recorded=True)
    results = gallery.search(v1, k=2, model_version="m1")
    assert results[0].identity_id == "alice"
    assert results[0].score == pytest.approx(1.0)
    gallery.delete("alice", actor="admin")
    assert gallery.identities() == ["bob"]
    assert all(c.identity_id != "alice" for c in gallery.search(v1, k=2, model_version="m1"))


def test_gallery_requires_consent_and_actor():
    gallery = InMemoryGallery()
    v = np.ones(4, dtype=np.float32)
    with pytest.raises(PermissionError):
        gallery.enroll("x", v, actor="admin", model_version="m1", consent_recorded=False)
    with pytest.raises(PermissionError):
        gallery.enroll("x", v, actor="", model_version="m1", consent_recorded=True)


def test_gallery_rejects_mixed_dimensions_and_empty_identity():
    gallery = InMemoryGallery()
    gallery.enroll(
        "alice",
        np.ones(4, dtype=np.float32),
        actor="admin",
        model_version="m1",
        consent_recorded=True,
    )
    with pytest.raises(ValueError):
        gallery.enroll(
            "bob",
            np.ones(3, dtype=np.float32),
            actor="admin",
            model_version="m1",
            consent_recorded=True,
        )
    with pytest.raises(ValueError):
        gallery.enroll(
            "",
            np.ones(4, dtype=np.float32),
            actor="admin",
            model_version="m1",
            consent_recorded=True,
        )


def test_gallery_never_compares_model_versions():
    gallery = InMemoryGallery()
    v = np.ones(4, dtype=np.float32)
    gallery.enroll("alice", v, actor="admin", model_version="m1", consent_recorded=True)
    assert gallery.search(v, k=5, model_version="m2") == []
    with pytest.raises(ValueError):
        gallery.enroll("alice", v, actor="admin", model_version="m2", consent_recorded=True)


def test_gallery_isolation_between_instances():
    reid = InMemoryGallery()
    hostel = InMemoryGallery()
    v = np.ones(4, dtype=np.float32)
    reid.enroll("alice", v, actor="admin", model_version="m1", consent_recorded=True)
    assert hostel.search(v, k=5, model_version="m1") == []
