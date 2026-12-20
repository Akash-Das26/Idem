"""Validate and encrypt a consented image set, and build identity-disjoint eval lists.

Usage:
    export IDEM_CONSENT_KEY="$(python -c 'from cryptography.fernet import Fernet; \
print(Fernet.generate_key().decode())')"
    python scripts/ingest_consented.py --manifest data/consented_raw/manifest.csv \
        --consents data/consented_raw/consents.csv --images-root data/consented_raw/images \
        --out-dir data/consented --lists-out eval/splits/consented.splits.json

Manifest CSV columns (required): image_path, person_id, consent_id, lighting,
angle_deg, distance_m, occlusion, device. Optional: captured_date, notes.
Consents CSV columns (required): consent_id, person_id, status, granted_date.
`status` must be `active`; `person_id` must be a pseudonym (no real names).

The script never copies raw images into the output directory. Each image is
encrypted with Fernet (key from IDEM_CONSENT_KEY) and written under
`<out-dir>/encrypted/<person_id>/`; an index with IDs, hashes and condition tags
is written to `<out-dir>/encrypted_index.json`. Raw images stay where they are and
should be deleted by the team after ingestion if the protocol requires it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from idem.evaluation.splits import make_splits, split_hash  # noqa: E402

REQUIRED_MANIFEST = (
    "image_path",
    "person_id",
    "consent_id",
    "lighting",
    "angle_deg",
    "distance_m",
    "occlusion",
    "device",
)
REQUIRED_CONSENTS = ("consent_id", "person_id", "status", "granted_date")
PSEUDONYM = re.compile(r"^[A-Za-z0-9_-]{3,32}$")
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
CONDITION_TAGS = ("lighting", "angle_deg", "distance_m", "occlusion", "device")


class ConsentError(RuntimeError):
    pass


def _load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise ConsentError(f"file not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ConsentError(f"empty CSV: {path}")
    return [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in rows]


def load_consents(path: Path) -> dict[str, dict[str, str]]:
    rows = _load_csv(path)
    missing = [c for c in REQUIRED_CONSENTS if c not in rows[0]]
    if missing:
        raise ConsentError(f"consents CSV missing columns: {missing}")
    consents: dict[str, dict[str, str]] = {}
    for row in rows:
        consent_id = row["consent_id"]
        if not consent_id:
            raise ConsentError("consent row has an empty consent_id")
        if consent_id in consents:
            raise ConsentError(f"duplicate consent_id: {consent_id}")
        if row["status"].lower() != "active":
            raise ConsentError(
                f"consent {consent_id} is not active (status={row['status']!r}); "
                "revoked/withdrawn consent must not be ingested"
            )
        if not PSEUDONYM.match(row["person_id"]):
            raise ConsentError(f"person_id must be a pseudonym: {row['person_id']!r}")
        consents[consent_id] = row
    return consents


def validate_manifest(
    manifest_path: Path,
    consents: dict[str, dict[str, str]],
    images_root: Path,
    *,
    min_images: int = 4,
) -> list[dict[str, Any]]:
    rows = _load_csv(manifest_path)
    missing = [c for c in REQUIRED_MANIFEST if c not in rows[0]]
    if missing:
        raise ConsentError(f"manifest CSV missing columns: {missing}")
    if min_images < 1:
        raise ConsentError("min-images must be at least 1")
    root = images_root.resolve()
    seen_paths: set[str] = set()
    validated: list[dict[str, Any]] = []
    for line_no, row in enumerate(rows, start=2):
        person_id = row["person_id"]
        consent_id = row["consent_id"]
        if not PSEUDONYM.match(person_id):
            raise ConsentError(f"line {line_no}: person_id must be a pseudonym: {person_id!r}")
        consent = consents.get(consent_id)
        if consent is None:
            raise ConsentError(f"line {line_no}: unknown consent_id: {consent_id!r}")
        if consent["person_id"] != person_id:
            raise ConsentError(
                f"line {line_no}: consent {consent_id} belongs to a different person"
            )
        for tag in CONDITION_TAGS:
            if not row[tag]:
                raise ConsentError(f"line {line_no}: condition tag {tag!r} is empty")
        raw_path = Path(row["image_path"])
        if not raw_path.is_absolute():
            raw_path = root / raw_path
        resolved = raw_path.resolve()
        if root not in resolved.parents:
            raise ConsentError(f"line {line_no}: image path is outside images-root: {raw_path}")
        if resolved.suffix.lower() not in ALLOWED_SUFFIXES:
            raise ConsentError(f"line {line_no}: unsupported image suffix: {resolved.suffix}")
        if not resolved.exists() or not resolved.is_file():
            raise ConsentError(f"line {line_no}: image file missing: {resolved}")
        key = str(resolved)
        if key in seen_paths:
            raise ConsentError(f"line {line_no}: duplicate image path: {raw_path}")
        seen_paths.add(key)
        validated.append({**row, "_resolved_path": resolved, "_line": line_no})
    counts: dict[str, int] = {}
    for row in validated:
        counts[row["person_id"]] = counts.get(row["person_id"], 0) + 1
    low = {pid: count for pid, count in counts.items() if count < min_images}
    if low:
        raise ConsentError(f"people below min-images={min_images}: {low}")
    return validated


def _check_out_dir(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    if resolved == ROOT:
        raise ConsentError(
            "consented data must live outside git-tracked paths; use a folder under data/"
        )
    if ROOT in resolved.parents:
        rel = resolved.relative_to(ROOT)
        if not rel.parts or rel.parts[0] != "data":
            raise ConsentError(
                "consented data must live outside git-tracked paths; "
                f"use a folder under data/: {rel}"
            )


def _fernet() -> Fernet:
    raw = os.environ.get("IDEM_CONSENT_KEY", "").strip()
    if not raw:
        raise ConsentError(
            "IDEM_CONSENT_KEY is not set. Generate one with: "
            'python -c "from cryptography.fernet import Fernet; '
            'print(Fernet.generate_key().decode())"'
        )
    try:
        return Fernet(raw.encode("ascii"))
    except (ValueError, TypeError) as exc:
        raise ConsentError("IDEM_CONSENT_KEY is not a valid Fernet key") from exc


def ingest(
    *,
    manifest_path: Path,
    consents_path: Path,
    images_root: Path,
    out_dir: Path,
    lists_out: Path | None,
    min_images: int,
    seed: int,
    dataset: str,
) -> dict[str, Any]:
    consents = load_consents(consents_path)
    rows = validate_manifest(manifest_path, consents, images_root, min_images=min_images)
    _check_out_dir(out_dir)
    fernet = _fernet()
    index_path = out_dir / "encrypted_index.json"
    existing: dict[str, Any] = {}
    if index_path.exists():
        existing = json.loads(index_path.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = list(existing.get("entries", []))
    known_hashes = {entry["sha256"] for entry in entries}
    # Reject duplicate bytes across owners before writing any encrypted file, so a
    # failed ingest cannot leave unindexed ciphertext behind.
    existing_owner = {
        entry["sha256"]: (entry.get("person_id"), entry.get("consent_id")) for entry in entries
    }
    new_owner: dict[str, tuple[str, str]] = {}
    for row in rows:
        digest = hashlib.sha256(row["_resolved_path"].read_bytes()).hexdigest()
        owner = (row["person_id"], row["consent_id"])
        prior = existing_owner.get(digest)
        if prior is not None and prior != owner:
            raise ConsentError(
                f"duplicate image bytes across different person/consent: {prior[0]} and {owner[0]}"
            )
        prior_new = new_owner.get(digest)
        if prior_new is not None and prior_new != owner:
            raise ConsentError(
                "duplicate image bytes across different person/consent: "
                f"{prior_new[0]} and {owner[0]}"
            )
        new_owner.setdefault(digest, owner)
    out_dir.mkdir(parents=True, exist_ok=True)
    encrypted_root = out_dir / "encrypted"
    encrypted_root.mkdir(parents=True, exist_ok=True)
    added: list[dict[str, Any]] = []
    for row in rows:
        path = row["_resolved_path"]
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        image_id = f"{row['person_id']}-{digest[:12]}"
        target_dir = encrypted_root / row["person_id"]
        target = target_dir / f"{digest[:16]}.enc"
        entry = {
            "image_id": image_id,
            "person_id": row["person_id"],
            "consent_id": row["consent_id"],
            "sha256": digest,
            "encrypted_path": str(target.relative_to(out_dir)),
            "conditions": {tag: row[tag] for tag in CONDITION_TAGS},
            "captured_date": row.get("captured_date", ""),
            "notes": row.get("notes", ""),
            "source_filename": path.name,
        }
        if digest in known_hashes:
            old = next(item for item in entries if item["sha256"] == digest)
            if (old["person_id"], old["consent_id"]) != (
                entry["person_id"],
                entry["consent_id"],
            ):
                raise ConsentError(
                    "duplicate image bytes across different person/consent: "
                    f"{old['person_id']} and {entry['person_id']}"
                )
            # Same person and consent: refresh metadata without re-encrypting.
            old.update({**entry, "encrypted_path": old["encrypted_path"]})
            added.append(entry)
            continue
        token = fernet.encrypt(data)
        target_dir.mkdir(parents=True, exist_ok=True)
        target.write_bytes(token)
        os.chmod(target, 0o600)
        added.append(entry)
        entries.append(entry)
        known_hashes.add(digest)
    people = sorted({entry["person_id"] for entry in entries})
    splits = make_splits(people, seed=seed)
    index = {
        "dataset": dataset,
        "seed": seed,
        "key_source": "IDEM_CONSENT_KEY",
        "person_count": len(people),
        "image_count": len(entries),
        "people": people,
        "condition_values": {
            tag: sorted({entry["conditions"][tag] for entry in entries}) for tag in CONDITION_TAGS
        },
        "entries": entries,
    }
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    os.chmod(index_path, 0o600)
    lists = {
        "dataset": dataset,
        "seed": seed,
        "split_hash": split_hash(splits),
        "splits": splits,
        "identities": {
            person: [entry["image_id"] for entry in entries if entry["person_id"] == person]
            for person in people
        },
        "note": (
            "Pseudonymous IDs and condition tags only; images are encrypted at rest under "
            "the out-dir. Do not commit images or decrypted embeddings."
        ),
    }
    if lists_out is not None:
        lists_out.parent.mkdir(parents=True, exist_ok=True)
        lists_out.write_text(json.dumps(lists, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "people": len(people),
        "images_ingested": len(added),
        "images_total": len(entries),
        "encrypted_root": str(encrypted_root),
        "index": str(index_path),
        "lists": str(lists_out) if lists_out else None,
        "split_hash": lists["split_hash"],
        "condition_values": index["condition_values"],
    }


def decrypt_entry(index_path: Path, image_id: str, output_path: Path) -> Path:
    """Utility used by tests/authorised review: decrypt one indexed image."""
    index = json.loads(index_path.read_text(encoding="utf-8"))
    encrypted_root = (index_path.parent / "encrypted").resolve()
    for entry in index["entries"]:
        if entry["image_id"] == image_id:
            candidate = (index_path.parent / entry["encrypted_path"]).resolve()
            if encrypted_root not in candidate.parents:
                raise ConsentError("refusing to decrypt an entry outside encrypted root")
            token = candidate.read_bytes()
            try:
                raw = _fernet().decrypt(token)
            except InvalidToken as exc:
                raise ConsentError("cannot decrypt entry: wrong key or tampered data") from exc
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(raw)
            try:
                os.chmod(output_path, 0o600)
            except OSError:
                pass
            return output_path
    raise ConsentError(f"unknown image_id: {image_id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--consents", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--out-dir", default="data/consented")
    parser.add_argument("--lists-out", default="eval/splits/consented.splits.json")
    parser.add_argument("--min-images", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset", default="consented-stage2")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    lists_out = Path(args.lists_out)
    if not lists_out.is_absolute():
        lists_out = ROOT / lists_out
    try:
        summary = ingest(
            manifest_path=Path(args.manifest),
            consents_path=Path(args.consents),
            images_root=Path(args.images_root),
            out_dir=out_dir,
            lists_out=lists_out,
            min_images=args.min_images,
            seed=args.seed,
            dataset=args.dataset,
        )
    except ConsentError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
