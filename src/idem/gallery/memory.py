"""Permitted-template gallery (in-memory MVP) and short-lived recent-observation store.

Two gallery instances are used per deployment (Re-ID path vs hostel path) with
separate keys and no cross-access (D-04). Embeddings from different model
versions are never compared.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Protocol

import numpy as np

from idem.common.decision import Candidate
from idem.embedding.base import l2_normalize


class Gallery(Protocol):
    def enroll(
        self,
        identity_id: str,
        embeddings: np.ndarray,
        actor: str,
        model_version: str,
        consent_recorded: bool,
    ) -> None: ...
    def delete(self, identity_id: str, actor: str) -> None: ...
    def search(
        self, query: np.ndarray, k: int, model_version: str | None = None
    ) -> list[Candidate]: ...


class InMemoryGallery:
    def __init__(self) -> None:
        self._templates: dict[str, np.ndarray] = {}
        self._versions: dict[str, str] = {}

    def enroll(
        self,
        identity_id: str,
        embeddings: np.ndarray,
        actor: str,
        model_version: str,
        consent_recorded: bool,
    ) -> None:
        if not consent_recorded:
            raise PermissionError("enrollment refused: consent_recorded must be true")
        if not actor:
            raise PermissionError("enrollment refused: actor is required")
        if not identity_id or not identity_id.strip():
            raise ValueError("identity_id must be non-empty")
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("embeddings must be a non-empty (N, dim) array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("embeddings must be finite")
        existing_dims = {templates.shape[1] for templates in self._templates.values()}
        if existing_dims and arr.shape[1] not in existing_dims:
            raise ValueError("embedding dimension must match existing gallery templates")
        if identity_id in self._templates and self._versions[identity_id] != model_version:
            raise ValueError(
                "model version change requires re-enrollment or deletion of the stale identity"
            )
        self._templates[identity_id] = l2_normalize(arr)
        self._versions[identity_id] = model_version

    def delete(self, identity_id: str, actor: str) -> None:
        if not actor:
            raise PermissionError("delete refused: actor is required")
        self._templates.pop(identity_id, None)
        self._versions.pop(identity_id, None)

    def identities(self) -> list[str]:
        return sorted(self._templates)

    def model_version_of(self, identity_id: str) -> str | None:
        return self._versions.get(identity_id)

    def search(
        self, query: np.ndarray, k: int, model_version: str | None = None
    ) -> list[Candidate]:
        q = l2_normalize(np.asarray(query, dtype=np.float32).reshape(-1))
        scores: list[Candidate] = []
        for identity_id, templates in self._templates.items():
            if model_version is not None and self._versions[identity_id] != model_version:
                continue
            if templates.ndim != 2 or templates.shape[1] != q.shape[0]:
                continue
            best = float(np.max(templates @ q))
            scores.append(Candidate(identity_id=identity_id, score=min(1.0, max(-1.0, best))))
        scores.sort(key=lambda c: c.score, reverse=True)
        return scores[: max(0, k)]


@dataclass
class RecentEntry:
    source_id: str
    track_id: str
    timestamp: datetime  # effective time (aware)
    embedding: np.ndarray
    quality_score: float
    model_version: str
    observation_ids: list[str] = field(default_factory=list)
    identity_id: str | None = None


class RecentObservationStore:
    """Short-lived store for cross-source comparison (not a persistent watchlist)."""

    def __init__(self, window_minutes: float = 30.0) -> None:
        self.window = timedelta(minutes=window_minutes)
        self._entries: list[RecentEntry] = []

    def add(self, entry: RecentEntry) -> None:
        self._entries.append(entry)

    def purge(self, now: datetime) -> int:
        before = len(self._entries)
        self._entries = [e for e in self._entries if now - e.timestamp <= self.window]
        return before - len(self._entries)

    def recent(
        self,
        now: datetime,
        *,
        exclude_source: str | None = None,
        model_version: str | None = None,
        exclude_track: str | None = None,
    ) -> list[RecentEntry]:
        result = []
        for entry in self._entries:
            if now - entry.timestamp > self.window:
                continue
            if entry.timestamp - now > timedelta(seconds=1):
                continue
            if exclude_source is not None and entry.source_id == exclude_source:
                continue
            if model_version is not None and entry.model_version != model_version:
                continue
            if exclude_track is not None and entry.track_id == exclude_track:
                continue
            result.append(entry)
        return result

    def __len__(self) -> int:
        return len(self._entries)
