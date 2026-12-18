"""Embedding service: swappable embedder behind one interface."""

from idem.embedding.base import Embedder, l2_normalize
from idem.embedding.sface import SFaceEmbedder
from idem.embedding.stub import StubEmbedder

__all__ = ["Embedder", "SFaceEmbedder", "StubEmbedder", "l2_normalize"]
