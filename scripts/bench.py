"""Reproducible benchmark: detector/embedder latency, matching time, RSS, throughput.

Records hardware specs with every result. Stub runs are labelled "not evidence".
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from idem.alignment.align import align_face  # noqa: E402
from idem.common.config import load_config  # noqa: E402
from idem.detection_quality.base import as_bgr  # noqa: E402
from idem.evaluation.report import hardware_info  # noqa: E402
from idem.ingestion.synthetic import synthetic_image  # noqa: E402
from idem.pipeline.factory import build_detector, build_embedder  # noqa: E402
from idem.telemetry.metrics import percentile, rss_mb  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["stub", "onnx"], default="onnx")
    parser.add_argument("--out", default="eval/results/bench/bench.json")
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args(argv)

    cfg = load_config()
    detector = build_detector(cfg, args.backend)
    embedder = build_embedder(cfg, args.backend)
    image = synthetic_image(seed=1)
    img = as_bgr(image)
    landmarks = [
        (img.shape[1] * 0.32, img.shape[0] * 0.38),
        (img.shape[1] * 0.68, img.shape[0] * 0.38),
        (img.shape[1] * 0.50, img.shape[0] * 0.55),
        (img.shape[1] * 0.38, img.shape[0] * 0.72),
        (img.shape[1] * 0.62, img.shape[0] * 0.72),
    ]
    crop = align_face(img, landmarks)

    # Warm-up before timing.
    detector.detect(img)
    embedder.embed(crop[None, ...])

    detect_ms: list[float] = []
    for _ in range(args.runs):
        start = time.perf_counter()
        detector.detect(img)
        detect_ms.append((time.perf_counter() - start) * 1000.0)

    embed_ms: list[float] = []
    for _ in range(args.runs):
        start = time.perf_counter()
        embedder.embed(crop[None, ...])
        embed_ms.append((time.perf_counter() - start) * 1000.0)

    rng = np.random.default_rng(0)
    matching: dict[str, dict[str, float]] = {}
    for size in (1000, 10000):
        gallery = rng.standard_normal((size, embedder.dim)).astype(np.float32)
        gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
        query = gallery[0]
        for _ in range(3):
            _ = gallery @ query
        samples = []
        for _ in range(200):
            start = time.perf_counter()
            # Gallery templates are stored L2-normalized; search is one matmul.
            _ = gallery @ query
            samples.append((time.perf_counter() - start) * 1000.0)
        matching[str(size)] = {
            "p50_ms": round(percentile(samples, 50), 3),
            "p95_ms": round(percentile(samples, 95), 3),
        }

    detect_p50 = percentile(detect_ms, 50)
    detect_p95 = percentile(detect_ms, 95)
    embed_p50 = percentile(embed_ms, 50)
    embed_p95 = percentile(embed_ms, 95)
    per_face_p95 = detect_p95 + embed_p95
    throughput_6src_4fps = 6 * 4  # faces per second if one face per frame
    capacity_fps = 1000.0 / per_face_p95 if per_face_p95 > 0 else 0.0
    models_dir = cfg.resolve(cfg.paths.models_dir)
    model_sizes = {
        "detector_mb": round((models_dir / cfg.detector.model).stat().st_size / 1e6, 3)
        if (models_dir / cfg.detector.model).exists()
        else None,
        "embedder_mb": round((models_dir / cfg.embedder.model).stat().st_size / 1e6, 3)
        if (models_dir / cfg.embedder.model).exists()
        else None,
    }
    is_stub = args.backend == "stub"
    result = {
        "backend": args.backend,
        "not_evidence": is_stub,
        "evidence_label": "not evidence (stub)" if is_stub else "measured run",
        "hardware": hardware_info(),
        "model_versions": {"detector": detector.version, "embedder": embedder.version},
        "model_sizes": model_sizes,
        "detect_ms": {"p50": round(detect_p50, 3), "p95": round(detect_p95, 3)},
        "embed_ms": {"p50": round(embed_p50, 3), "p95": round(embed_p95, 3)},
        "detect_to_decision_p95_ms": round(per_face_p95, 3),
        "matching_ms": matching,
        "rss_mb": round(rss_mb(), 2),
        "throughput": {
            "required_faces_per_s_6_sources_4fps": throughput_6src_4fps,
            "estimated_capacity_faces_per_s": round(capacity_fps, 2),
            "note": "capacity = 1000 / (detect_p95 + embed_p95); excludes tracking/IO",
        },
        "runs": args.runs,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
