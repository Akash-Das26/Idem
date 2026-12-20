"""Delete a person's (or consent's) encrypted consented data and record the deletion.

Usage:
    python scripts/delete_consented.py --out-dir data/consented --person-id P001
    python scripts/delete_consented.py --out-dir data/consented --consent-id C-2026-001
    python scripts/delete_consented.py --out-dir data/consented --image-id P001-abc123def456

Deletes matching encrypted files, removes index entries, removes the section from
`eval/splits/consented.splits.json` when present, and appends a record (without
image bytes) to `<out-dir>/deletion_log.json`. Run this on consent withdrawal.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONDITION_TAGS = ("lighting", "angle_deg", "distance_m", "occlusion", "device")


def delete(
    out_dir: Path,
    *,
    person_id: str | None = None,
    consent_id: str | None = None,
    image_id: str | None = None,
    lists_path: Path | None = None,
    reason: str = "withdrawal",
) -> dict[str, Any]:
    if not (person_id or consent_id or image_id):
        raise ValueError("give at least one of --person-id, --consent-id, --image-id")
    index_path = out_dir / "encrypted_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"index not found: {index_path}")
    index: dict[str, Any] = json.loads(index_path.read_text(encoding="utf-8"))
    encrypted_root = (out_dir / "encrypted").resolve()
    matched: list[tuple[dict[str, Any], Path]] = []
    keep: list[dict[str, Any]] = []
    for entry in index.get("entries", []):
        # Every supplied selector must match, so adding a selector narrows a deletion.
        match = True
        if person_id is not None and entry.get("person_id") != person_id:
            match = False
        if consent_id is not None and entry.get("consent_id") != consent_id:
            match = False
        if image_id is not None and entry.get("image_id") != image_id:
            match = False
        if not match:
            keep.append(entry)
            continue
        rel_path = entry.get("encrypted_path")
        if not rel_path:
            raise ValueError("index entry has no encrypted_path")
        candidate = (out_dir / rel_path).resolve()
        # Never follow an index entry outside the encrypted data root.
        if candidate == encrypted_root or encrypted_root not in candidate.parents:
            raise ValueError(f"refusing to delete outside encrypted root: {rel_path}")
        matched.append((entry, candidate))
    deleted: list[dict[str, Any]] = []
    for entry, encrypted_path in matched:
        existed = encrypted_path.is_file()
        if existed:
            encrypted_path.unlink()
        deleted.append(
            {
                "image_id": entry.get("image_id"),
                "person_id": entry.get("person_id"),
                "consent_id": entry.get("consent_id"),
                "sha256": entry.get("sha256"),
                "encrypted_path": entry.get("encrypted_path"),
                "file_existed": existed,
            }
        )
    # Remove empty person directories.
    for person_dir in (out_dir / "encrypted").glob("*"):
        if person_dir.is_dir() and not any(person_dir.iterdir()):
            os.rmdir(person_dir)
    people = sorted({entry["person_id"] for entry in keep})
    index["entries"] = keep
    index["people"] = people
    index["person_count"] = len(people)
    index["image_count"] = len(keep)
    index["condition_values"] = {
        tag: sorted(
            {
                value
                for item in keep
                for value in [str(item.get("conditions", {}).get(tag, ""))]
                if value
            }
        )
        for tag in CONDITION_TAGS
    }
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    try:
        os.chmod(index_path, 0o600)
    except OSError:
        pass
    record = {
        "deleted_at": datetime.now(UTC).isoformat(),
        "reason": reason,
        "selector": {
            "person_id": person_id,
            "consent_id": consent_id,
            "image_id": image_id,
        },
        "deleted_count": len(deleted),
        "deleted": deleted,
        "remaining_images": len(keep),
    }
    log_path = out_dir / "deletion_log.json"
    log: list[dict[str, Any]] = []
    if log_path.exists():
        log = json.loads(log_path.read_text(encoding="utf-8"))
    log.append(record)
    log_path.write_text(json.dumps(log, indent=2, sort_keys=True), encoding="utf-8")
    try:
        os.chmod(log_path, 0o600)
    except OSError:
        pass
    if lists_path and lists_path.exists():
        lists = json.loads(lists_path.read_text(encoding="utf-8"))
        removed = {entry.get("image_id") for entry in deleted if entry.get("image_id")}
        identities = lists.get("identities", {})
        for person, ids in list(identities.items()):
            remaining = [i for i in ids if i not in removed]
            if not remaining:
                identities.pop(person, None)
            else:
                identities[person] = remaining
        lists.pop("splits", None)
        lists.pop("split_hash", None)
        lists["note"] = "Deletion run applied; rebuild splits with a new seed after any withdrawal."
        lists_path.write_text(json.dumps(lists, indent=2, sort_keys=True), encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/consented")
    parser.add_argument("--person-id", default=None)
    parser.add_argument("--consent-id", default=None)
    parser.add_argument("--image-id", default=None)
    parser.add_argument("--lists-path", default=None)
    parser.add_argument("--reason", default="withdrawal")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    lists_path = None
    if args.lists_path:
        lists_path = Path(args.lists_path)
        if not lists_path.is_absolute():
            lists_path = ROOT / lists_path
    elif (ROOT / "eval" / "splits" / "consented.splits.json").exists():
        lists_path = ROOT / "eval" / "splits" / "consented.splits.json"
    try:
        record = delete(
            out_dir,
            person_id=args.person_id,
            consent_id=args.consent_id,
            image_id=args.image_id,
            lists_path=lists_path,
            reason=args.reason,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in record.items() if k != "deleted"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
