"""Tests for pinned model download integrity."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fetch_models", ROOT / "scripts" / "fetch_models.py")
assert SPEC is not None and SPEC.loader is not None
fetch_models = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = fetch_models
SPEC.loader.exec_module(fetch_models)


class FakeResponse:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def read(self, size: int = -1) -> bytes:
        chunk = self._data[:size]
        self._data = self._data[size:]
        return chunk


def test_download_rejects_bad_checksum_without_replacing_dest(tmp_path, monkeypatch):
    dest = tmp_path / "model.onnx"
    monkeypatch.setattr(
        fetch_models.urllib.request, "urlopen", lambda *args, **kwargs: FakeResponse(b"bad")
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch_models.download("https://example.invalid/model.onnx", dest, "0" * 64)
    assert not dest.exists()
    assert not dest.with_suffix(dest.suffix + ".part").exists()


def test_download_writes_dest_after_checksum_matches(tmp_path, monkeypatch):
    payload = b"good model bytes"
    dest = tmp_path / "model.onnx"
    monkeypatch.setattr(
        fetch_models.urllib.request,
        "urlopen",
        lambda *args, **kwargs: FakeResponse(payload),
    )
    fetch_models.download(
        "https://example.invalid/model.onnx", dest, hashlib.sha256(payload).hexdigest()
    )
    assert dest.read_bytes() == payload
    assert not dest.with_suffix(dest.suffix + ".part").exists()
