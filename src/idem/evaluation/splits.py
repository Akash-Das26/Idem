"""Seeded identity-disjoint splits (70/15/15 by default)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _bucket(seed: int, identity: str) -> float:
    digest = hashlib.sha256(f"{seed}:{identity}".encode()).hexdigest()
    return int(digest[:16], 16) / float(1 << 64)


def make_splits(
    identities: list[str],
    *,
    seed: int = 0,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, str]:
    """Return identity -> split ('train'|'val'|'test'), deterministic and disjoint."""
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1")
    train_end = ratios[0]
    val_end = ratios[0] + ratios[1]
    result: dict[str, str] = {}
    for identity in sorted(set(identities)):
        b = _bucket(seed, identity)
        if b < train_end:
            result[identity] = "train"
        elif b < val_end:
            result[identity] = "val"
        else:
            result[identity] = "test"
    return result


def split_hash(splits: dict[str, str]) -> str:
    payload = json.dumps(splits, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_splits(
    path: str | Path, splits: dict[str, str], meta: dict[str, object] | None = None
) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    digest = split_hash(splits)
    body = {"splits": splits, "split_hash": digest, "meta": meta or {}}
    out.write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    return digest


def read_splits(path: str | Path) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    splits = data["splits"] if "splits" in data else data
    return {str(k): str(v) for k, v in splits.items()}
