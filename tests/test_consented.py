"""Tests for the consented-set ingestion and deletion tooling (synthetic images only)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from cryptography.fernet import Fernet
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _write_images(root: Path) -> None:
    for offset, person in enumerate(("P001", "P002")):
        folder = root / person
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(4):
            image = Image.new("RGB", (32, 32), (index * 40, 10 + offset * 60, 20))
            image.save(folder / f"img{index}.png")


def _write_csvs(base: Path) -> tuple[Path, Path, Path]:
    images = base / "images"
    _write_images(images)
    consents = base / "consents.csv"
    with consents.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["consent_id", "person_id", "status", "granted_date"])
        writer.writerow(["C1", "P001", "active", "2026-12-19"])
        writer.writerow(["C2", "P002", "active", "2026-12-19"])
    manifest = base / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "image_path",
                "person_id",
                "consent_id",
                "lighting",
                "angle_deg",
                "distance_m",
                "occlusion",
                "device",
            ]
        )
        for person, consent in (("P001", "C1"), ("P002", "C2")):
            for index in range(4):
                writer.writerow(
                    [
                        f"{person}/img{index}.png",
                        person,
                        consent,
                        "bright" if index % 2 else "dim",
                        str(index * 15),
                        "1.5",
                        "none",
                        "webcam",
                    ]
                )
    return manifest, consents, images


def _run(script: str, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ingest_encrypts_and_delete_removes_person(tmp_path: Path) -> None:
    manifest, consents, images = _write_csvs(tmp_path)
    key = Fernet.generate_key().decode()
    env = {**os.environ, "IDEM_CONSENT_KEY": key}
    out_dir = tmp_path / "consented"
    lists = tmp_path / "lists.json"
    result = _run(
        "ingest_consented.py",
        [
            "--manifest",
            str(manifest),
            "--consents",
            str(consents),
            "--images-root",
            str(images),
            "--out-dir",
            str(out_dir),
            "--lists-out",
            str(lists),
        ],
        env,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["people"] == 2
    assert summary["images_total"] == 8
    index = json.loads((out_dir / "encrypted_index.json").read_text(encoding="utf-8"))
    assert index["image_count"] == 8
    encrypted = list((out_dir / "encrypted").rglob("*.enc"))
    assert len(encrypted) == 8
    # Ciphertext must not equal the raw PNG bytes, and the key must decrypt it.
    first = index["entries"][0]
    token = (out_dir / first["encrypted_path"]).read_bytes()
    raw = images / "P001" / "img0.png"
    assert token != raw.read_bytes()
    assert Fernet(key.encode()).decrypt(token) == raw.read_bytes()

    delete_result = _run(
        "delete_consented.py",
        [
            "--out-dir",
            str(out_dir),
            "--person-id",
            "P001",
            "--lists-path",
            str(lists),
        ],
        env,
    )
    assert delete_result.returncode == 0, delete_result.stderr
    record = json.loads(delete_result.stdout)
    assert record["deleted_count"] == 4
    after = json.loads((out_dir / "encrypted_index.json").read_text(encoding="utf-8"))
    assert after["person_count"] == 1
    assert all(entry["person_id"] == "P002" for entry in after["entries"])
    assert not (out_dir / "encrypted" / "P001").exists()
    log = json.loads((out_dir / "deletion_log.json").read_text(encoding="utf-8"))
    assert log[-1]["deleted_count"] == 4
    after_lists = json.loads(lists.read_text(encoding="utf-8"))
    assert "splits" not in after_lists
    assert "split_hash" not in after_lists


def test_ingest_rejects_missing_consent_and_bad_key(tmp_path: Path) -> None:
    manifest, consents, images = _write_csvs(tmp_path)
    env_no_key = {k: v for k, v in os.environ.items() if k != "IDEM_CONSENT_KEY"}
    result = _run(
        "ingest_consented.py",
        [
            "--manifest",
            str(manifest),
            "--consents",
            str(consents),
            "--images-root",
            str(images),
            "--out-dir",
            str(tmp_path / "out"),
            "--lists-out",
            str(tmp_path / "lists.json"),
        ],
        env_no_key,
    )
    assert result.returncode == 1
    assert "IDEM_CONSENT_KEY" in result.stderr

    bad_consents = tmp_path / "bad_consents.csv"
    bad_consents.write_text(
        "consent_id,person_id,status,granted_date\nC1,P001,withdrawn,2026-12-19\n",
        encoding="utf-8",
    )
    env = {**os.environ, "IDEM_CONSENT_KEY": Fernet.generate_key().decode()}
    result = _run(
        "ingest_consented.py",
        [
            "--manifest",
            str(manifest),
            "--consents",
            str(bad_consents),
            "--images-root",
            str(images),
            "--out-dir",
            str(tmp_path / "out"),
            "--lists-out",
            str(tmp_path / "lists.json"),
        ],
        env,
    )
    assert result.returncode == 1
    assert "not active" in result.stderr


def test_ingest_rejects_repo_tracked_output_dir(tmp_path: Path) -> None:
    manifest, consents, images = _write_csvs(tmp_path)
    env = {**os.environ, "IDEM_CONSENT_KEY": Fernet.generate_key().decode()}
    result = _run(
        "ingest_consented.py",
        [
            "--manifest",
            str(manifest),
            "--consents",
            str(consents),
            "--images-root",
            str(images),
            "--out-dir",
            str(ROOT / "eval" / "bad_out"),
            "--lists-out",
            str(tmp_path / "lists.json"),
        ],
        env,
    )
    assert result.returncode == 1
    assert "outside git-tracked paths" in result.stderr


def test_ingest_rejects_repository_root_as_output_dir(tmp_path: Path) -> None:
    manifest, consents, images = _write_csvs(tmp_path)
    env = {**os.environ, "IDEM_CONSENT_KEY": Fernet.generate_key().decode()}
    result = _run(
        "ingest_consented.py",
        [
            "--manifest",
            str(manifest),
            "--consents",
            str(consents),
            "--images-root",
            str(images),
            "--out-dir",
            str(ROOT),
            "--lists-out",
            str(tmp_path / "lists.json"),
        ],
        env,
    )
    assert result.returncode == 1
    assert "outside git-tracked paths" in result.stderr


def test_delete_refuses_index_path_outside_encrypted_root(tmp_path: Path) -> None:
    out_dir = tmp_path / "consented"
    (out_dir / "encrypted").mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("must stay", encoding="utf-8")
    index = {
        "entries": [
            {
                "image_id": "P001-x",
                "person_id": "P001",
                "consent_id": "C1",
                "sha256": "abc",
                "encrypted_path": "../victim.txt",
                "conditions": {},
            }
        ],
        "people": ["P001"],
        "person_count": 1,
        "image_count": 1,
    }
    (out_dir / "encrypted_index.json").write_text(json.dumps(index), encoding="utf-8")
    result = _run(
        "delete_consented.py",
        ["--out-dir", str(out_dir), "--person-id", "P001"],
        dict(os.environ),
    )
    assert result.returncode == 1
    assert "outside encrypted root" in result.stderr
    assert victim.read_text(encoding="utf-8") == "must stay"


def test_ingest_duplicate_bytes_across_people_leaves_no_orphan_file(tmp_path: Path) -> None:
    manifest, consents, images = _write_csvs(tmp_path)
    # Give P002 the same bytes as P001's first image.
    (images / "P002" / "img0.png").write_bytes((images / "P001" / "img0.png").read_bytes())
    env = {**os.environ, "IDEM_CONSENT_KEY": Fernet.generate_key().decode()}
    out_dir = tmp_path / "consented"
    result = _run(
        "ingest_consented.py",
        [
            "--manifest",
            str(manifest),
            "--consents",
            str(consents),
            "--images-root",
            str(images),
            "--out-dir",
            str(out_dir),
            "--lists-out",
            str(tmp_path / "lists.json"),
        ],
        env,
    )
    assert result.returncode == 1
    assert "duplicate image bytes" in result.stderr
    assert not (out_dir / "encrypted" / "P002").exists()


def test_ingest_late_duplicate_leaves_no_unindexed_ciphertext(tmp_path: Path) -> None:
    manifest, consents, images = _write_csvs(tmp_path)
    # Conflict on the last manifest row; earlier rows must not be encrypted first.
    (images / "P002" / "img3.png").write_bytes((images / "P001" / "img0.png").read_bytes())
    env = {**os.environ, "IDEM_CONSENT_KEY": Fernet.generate_key().decode()}
    out_dir = tmp_path / "consented"
    result = _run(
        "ingest_consented.py",
        [
            "--manifest",
            str(manifest),
            "--consents",
            str(consents),
            "--images-root",
            str(images),
            "--out-dir",
            str(out_dir),
            "--lists-out",
            str(tmp_path / "lists.json"),
        ],
        env,
    )
    assert result.returncode == 1
    assert "duplicate image bytes" in result.stderr
    assert not (out_dir / "encrypted").exists()


def test_delete_requires_every_supplied_selector(tmp_path: Path) -> None:
    manifest, consents, images = _write_csvs(tmp_path)
    env = {**os.environ, "IDEM_CONSENT_KEY": Fernet.generate_key().decode()}
    out_dir = tmp_path / "consented"
    lists = tmp_path / "lists.json"
    ingest = _run(
        "ingest_consented.py",
        [
            "--manifest",
            str(manifest),
            "--consents",
            str(consents),
            "--images-root",
            str(images),
            "--out-dir",
            str(out_dir),
            "--lists-out",
            str(lists),
        ],
        env,
    )
    assert ingest.returncode == 0, ingest.stderr
    mismatch = _run(
        "delete_consented.py",
        [
            "--out-dir",
            str(out_dir),
            "--person-id",
            "P001",
            "--consent-id",
            "C2",
            "--lists-path",
            str(lists),
        ],
        env,
    )
    assert mismatch.returncode == 0, mismatch.stderr
    assert json.loads(mismatch.stdout)["deleted_count"] == 0
    index = json.loads((out_dir / "encrypted_index.json").read_text(encoding="utf-8"))
    assert index["image_count"] == 8
    match = _run(
        "delete_consented.py",
        [
            "--out-dir",
            str(out_dir),
            "--person-id",
            "P001",
            "--consent-id",
            "C1",
            "--lists-path",
            str(lists),
        ],
        env,
    )
    assert match.returncode == 0, match.stderr
    assert json.loads(match.stdout)["deleted_count"] == 4
