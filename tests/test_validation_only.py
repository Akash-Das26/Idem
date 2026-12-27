"""Tests for the validation-only mode of scripts/run_face_eval.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_face_eval", ROOT / "scripts/run_face_eval.py")
assert SPEC is not None and SPEC.loader is not None
run_face_eval = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_face_eval
SPEC.loader.exec_module(run_face_eval)


class FakeFuture:
    def result(self) -> dict[str, Any]:
        return {
            "records": [
                {
                    "quality_state": "usable",
                    "detect_ms": 1.0,
                    "quality_ms": 0.5,
                    "align_ms": 0.5,
                    "embed_ms": 2.0,
                }
            ],
            "rss_mb": 120.0,
        }


class FakePool:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __enter__(self) -> FakePool:
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def submit(self, *args: Any, **kwargs: Any) -> FakeFuture:
        return FakeFuture()


def _synthetic_faces_npz(path: Path) -> None:
    rng = np.random.default_rng(0)
    n_identities = 20
    images_per_identity = 3
    embeddings = rng.standard_normal((n_identities * images_per_identity, 128)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    identities = [f"id-{i:03d}" for i in range(n_identities) for _ in range(images_per_identity)]
    image_ids = [f"img-{i:04d}.jpg" for i in range(len(identities))]
    n = len(identities)
    np.savez(
        path,
        image_ids=np.asarray(image_ids, dtype=str),
        identities=np.asarray(identities, dtype=str),
        detected=np.ones(n, dtype=np.int8),
        quality_state=np.asarray(["usable"] * n, dtype=str),
        quality_score=np.ones(n, dtype=np.float32),
        quality_issues=np.asarray([""] * n, dtype=str),
        det_conf=np.full(n, 0.99, dtype=np.float32),
        detect_ms=np.full(n, 1.0, dtype=np.float32),
        quality_ms=np.full(n, 0.5, dtype=np.float32),
        align_ms=np.full(n, 0.5, dtype=np.float32),
        embed_ms=np.full(n, 2.0, dtype=np.float32),
        embedding_index=np.arange(n, dtype=np.int32),
        embeddings=embeddings,
    )


def _arrays_for_items(items: list[tuple[str, str]]) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    n = len(items)
    embeddings = rng.standard_normal((n, 128)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    image_ids = [image_id for image_id, _ in items]
    identities = [identity for _, identity in items]
    return {
        "image_ids": np.asarray(image_ids, dtype=str),
        "identities": np.asarray(identities, dtype=str),
        "detected": np.ones(n, dtype=np.int8),
        "quality_state": np.asarray(["usable"] * n, dtype=str),
        "quality_score": np.ones(n, dtype=np.float32),
        "quality_issues": np.asarray([""] * n, dtype=str),
        "det_conf": np.full(n, 0.99, dtype=np.float32),
        "detect_ms": np.full(n, 1.0, dtype=np.float32),
        "quality_ms": np.full(n, 0.5, dtype=np.float32),
        "align_ms": np.full(n, 0.5, dtype=np.float32),
        "embed_ms": np.full(n, 2.0, dtype=np.float32),
        "embedding_index": np.arange(n, dtype=np.int32),
        "embeddings": embeddings,
        "embedded_image_ids": np.asarray(image_ids, dtype=str),
        "embedded_identities": np.asarray(identities, dtype=str),
        "stats": {"images_processed": n, "embeddings": n},
    }


def test_validation_only_extraction_filters_to_val_identities(
    tmp_path: Path, monkeypatch: Any
) -> None:
    identities_path = tmp_path / "identities.txt"
    rows = [f"img-{i:03d}-{j}.jpg id-{i:03d}" for i in range(20) for j in range(3)]
    identities_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    seen: dict[str, Any] = {}

    def fake_extract(
        images_dir: Any, items: list[tuple[str, str]], **kwargs: Any
    ) -> dict[str, Any]:
        seen["items"] = items
        return _arrays_for_items(items)

    monkeypatch.setattr(run_face_eval, "extract_faces", fake_extract)
    monkeypatch.setattr(run_face_eval, "ROOT", tmp_path)
    monkeypatch.setattr(run_face_eval, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(run_face_eval, "children_rss_mb", lambda: 0.0)
    out = tmp_path / "out"
    work = tmp_path / "work"
    argv = [
        "--images-dir",
        str(tmp_path),
        "--identities",
        str(identities_path),
        "--out",
        str(out),
        "--work-dir",
        str(work),
        "--dataset",
        "synthetic-validation-test",
        "--run-id",
        "validation-only-extract-check",
        "--validation-only",
        "--bench-sample",
        "1",
        "--n-genuine",
        "20",
        "--n-impostor",
        "20",
    ]
    assert run_face_eval.main(argv) == 0
    extracted_identities = {identity for _, identity in seen["items"]}
    # With seed 0, 2 of 20 identities are in val (3 images each); test/train are not extracted.
    assert len(seen["items"]) == 6
    assert len(extracted_identities) == 2
    metrics = json.loads((out / "validation_metrics.json").read_text(encoding="utf-8"))
    assert metrics["validation_only"] is True
    assert metrics["verification"]["pair_counts"]["val"]["total"] == 40
    assert "test" not in metrics["verification"]["pair_counts"]
    assert metrics["subset_note"].find("test identities not extracted") >= 0
    assert not (work / "pairs_test.jsonl").exists()


def test_validation_only_skips_test_pairs_and_reports_val_only(
    tmp_path: Path, monkeypatch: Any
) -> None:
    faces_path = tmp_path / "faces.npz"
    _synthetic_faces_npz(faces_path)
    out = tmp_path / "out"
    work = tmp_path / "work"
    monkeypatch.setattr(run_face_eval, "ROOT", tmp_path)
    monkeypatch.setattr(run_face_eval, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(run_face_eval, "children_rss_mb", lambda: 0.0)
    argv = [
        "--images-dir",
        str(tmp_path),
        "--faces-npz",
        str(faces_path),
        "--out",
        str(out),
        "--work-dir",
        str(work),
        "--dataset",
        "synthetic-validation-test",
        "--run-id",
        "validation-only-check",
        "--validation-only",
        "--bench-sample",
        "1",
    ]
    assert run_face_eval.main(argv) == 0
    metrics_path = out / "validation_metrics.json"
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["validation_only"] is True
    assert metrics["test_split_evaluated"] is False
    assert "test" not in metrics["verification"]["pair_counts"]
    assert "val" in metrics["verification"]["pair_counts"]
    assert metrics["run_metadata"]["pair_hashes"].keys() == {"val"}
    assert not (out / "REPORT.md").exists()
    assert not (out / "robustness.json").exists()
    assert not (work / "pairs_test.jsonl").exists()
    assert (work / "pairs_val.jsonl").exists()
    assert metrics["calibration"]["split"] == "validation"
    assert "rank_1" in metrics["open_set"]["rank"]
    assert metrics["detection"]["val"]["images"] > 0
    assert metrics["latency"]["total_ms"]["n"] == 1
