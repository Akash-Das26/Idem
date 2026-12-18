"""Append-only hash-chained audit log helpers (docs 8.5).

row_hash = SHA256(prev_hash || canonical_json(row)). Any tamper of a row or a
broken link makes verify_chain() fail.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

GENESIS_HASH = "0" * 64


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_row_hash(prev_hash: str, row: dict[str, Any]) -> str:
    payload = prev_hash + canonical_json(row)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def append_row(rows: list[dict[str, Any]], row: dict[str, Any]) -> dict[str, Any]:
    """Append a row with prev_hash/row_hash to an in-memory chain."""
    prev_hash = rows[-1]["row_hash"] if rows else GENESIS_HASH
    entry = dict(row)
    entry["prev_hash"] = prev_hash
    entry["row_hash"] = compute_row_hash(prev_hash, row)
    rows.append(entry)
    return entry


def verify_chain(rows: list[dict[str, Any]]) -> bool:
    """Verify the hash chain. A prefix may be purged; links between remaining rows must hold."""
    previous_hash: str | None = None
    for row in rows:
        stored = row.get("row_hash")
        prev = row.get("prev_hash")
        if not isinstance(stored, str) or not isinstance(prev, str):
            return False
        body = {k: v for k, v in row.items() if k not in ("row_hash", "prev_hash", "seq")}
        if compute_row_hash(prev, body) != stored:
            return False
        if previous_hash is not None and prev != previous_hash:
            return False
        previous_hash = stored
    return True
