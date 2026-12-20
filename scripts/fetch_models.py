"""Download and checksum pinned models listed in models/MODELS.lock.

Usage:
    python scripts/fetch_models.py            # download missing models, verify all
    python scripts/fetch_models.py --verify   # verify local files only
    python scripts/fetch_models.py --check    # report status, do not download

The lock file is the source of truth for URL, SHA256 and license. A file whose
checksum does not match is a hard error. Nothing is downloaded without a lock entry.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "models" / "MODELS.lock"
DEFAULT_DIR = ROOT / "models"


@dataclass(frozen=True)
class ModelEntry:
    name: str
    filename: str
    url: str
    sha256: str
    license: str
    license_url: str
    note: str


def load_lock(path: Path = LOCK_PATH) -> list[ModelEntry]:
    entries: list[ModelEntry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) != 7:
            raise ValueError(f"bad lock line (expected 7 fields): {line}")
        entries.append(ModelEntry(*parts))
    return entries


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_sha256: str | None = None) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"model URL must use https: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:  # nosec B310 - scheme checked to https
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        if expected_sha256 is not None:
            actual = sha256_file(tmp)
            if actual != expected_sha256:
                raise ValueError(
                    f"checksum mismatch for {dest.name}: expected {expected_sha256}, got {actual}"
                )
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="verify only, never download")
    parser.add_argument("--check", action="store_true", help="report status only")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="model directory")
    args = parser.parse_args(argv)

    entries = load_lock()
    errors = 0
    for entry in entries:
        dest = args.dir / entry.filename
        if not dest.exists():
            if args.verify or args.check:
                print(f"MISSING {entry.name}: {dest}")
                errors += 1
                continue
            print(f"FETCH   {entry.name}: {entry.url}")
            try:
                download(entry.url, dest, entry.sha256)
            except Exception as exc:  # noqa: BLE001 - report and fail
                print(f"ERROR   {entry.name}: download failed: {exc}")
                errors += 1
                continue
        actual = sha256_file(dest)
        if actual != entry.sha256:
            print(f"BADSUM  {entry.name}: expected {entry.sha256}, got {actual}")
            errors += 1
        else:
            print(f"OK      {entry.name}: {actual}  license={entry.license}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
