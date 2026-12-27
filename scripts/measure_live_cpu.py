"""Measure CPU and memory while recorded sources play at real-time frame rate.

Provide one recorded clip per source. Clips are opened with VideoFileAdapter,
sampled at --fps, paced to wall time by RealtimePacedAdapter, and processed by
one pipeline per source in one process with shared detector/embedder sessions.
No video, face data or clips are written by this script.

Synthetic clips are allowed for performance measurement only; pass
--synthetic-clips so the output is labelled not evidence for accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from idem.anomaly.rules import AnomalyEngine  # noqa: E402
from idem.common.config import load_config, load_zones  # noqa: E402
from idem.common.decision import PolicyConfig  # noqa: E402
from idem.common.time import utcnow  # noqa: E402
from idem.decision.policy import build_policy  # noqa: E402
from idem.evaluation.report import hardware_info  # noqa: E402
from idem.gallery.memory import InMemoryGallery, RecentObservationStore  # noqa: E402
from idem.ingestion.file_adapter import RealtimePacedAdapter, VideoFileAdapter  # noqa: E402
from idem.pipeline.factory import (  # noqa: E402
    build_detector,
    build_embedder,
    build_quality_gate,
)
from idem.pipeline.single_stream import PipelineResult, SingleStreamPipeline, SourceSpec  # noqa: E402
from idem.telemetry.metrics import current_rss_mb, rss_mb  # noqa: E402

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _clip_available_frames(path: Path, target_fps: float) -> tuple[int, float, float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open clip: {path}")
    try:
        native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()
    step = max(1, int(round(native_fps / max(target_fps, 1e-6))))
    available = (frame_count + step - 1) // step if frame_count > 0 else 0
    return available, native_fps, frame_count / native_fps if native_fps > 0 else 0.0


def _build_pipeline(
    cfg: Any,
    detector: Any,
    embedder: Any,
    gallery: InMemoryGallery,
    zones: Any,
    policy: Any,
) -> SingleStreamPipeline:
    threshold = policy.threshold if isinstance(policy, PolicyConfig) else None
    calibration_id = policy.calibration_id if isinstance(policy, PolicyConfig) else None
    engine = AnomalyEngine(cfg.anomaly, zones, threshold=threshold, calibration_id=calibration_id)
    recent = RecentObservationStore(cfg.matching.cross_source.window_minutes)
    return SingleStreamPipeline(
        cfg,
        detector,
        build_quality_gate(cfg),
        embedder,
        gallery,
        policy,
        zones=zones,
        anomaly_engine=engine,
        recent_store=recent,
        store=None,
        adaptive_sampling=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips-dir", default="data/live_stream/clips")
    parser.add_argument("--sources", type=int, default=6)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--backend", choices=["stub", "onnx"], default="onnx")
    parser.add_argument("--out", default="eval/results/live-stream/live_cpu.json")
    parser.add_argument(
        "--synthetic-clips",
        action="store_true",
        help="label the run as synthetic clips (performance only, not accuracy evidence)",
    )
    args = parser.parse_args(argv)

    if args.sources < 1:
        print("--sources must be >= 1", file=sys.stderr)
        return 2
    if args.duration <= 0 or args.fps <= 0:
        print("--duration and --fps must be > 0", file=sys.stderr)
        return 2

    clips_dir = Path(args.clips_dir)
    if not clips_dir.is_absolute():
        clips_dir = ROOT / clips_dir
    clips = (
        sorted(
            p for p in clips_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
        if clips_dir.is_dir()
        else []
    )
    if len(clips) < args.sources:
        print(
            f"need {args.sources} clips in {clips_dir}, found {len(clips)}",
            file=sys.stderr,
        )
        return 2
    clips = clips[: args.sources]
    max_frames = max(1, int(round(args.duration * args.fps)))
    clip_info: list[dict[str, Any]] = []
    for clip in clips:
        available, native_fps, seconds = _clip_available_frames(clip, args.fps)
        if available < max_frames:
            print(
                f"clip {clip.name} has {available} usable frames at {args.fps} fps "
                f"({seconds:.2f}s), need {max_frames}",
                file=sys.stderr,
            )
            return 2
        clip_info.append(
            {
                "name": clip.name,
                "size_bytes": clip.stat().st_size,
                "native_fps": round(native_fps, 3),
                "duration_s": round(seconds, 3),
                "usable_frames_at_target_fps": available,
            }
        )

    cfg = load_config()
    detector = build_detector(cfg, args.backend)
    embedder = build_embedder(cfg, args.backend)
    zones = load_zones(cfg.resolve(cfg.anomaly.zones_file))
    policy = build_policy(cfg.matching.gallery)
    gallery = InMemoryGallery()

    # Warm up ONNX sessions before timing; the gallery stays empty (no enrolments).
    detector.detect(np.zeros((240, 320, 3), dtype=np.uint8))
    embedder.embed(np.zeros((1, 112, 112, 3), dtype=np.uint8))

    start_time = utcnow()
    start_event = threading.Event()
    results: list[PipelineResult | None] = [None] * args.sources
    errors: list[str | None] = [None] * args.sources
    paced_adapters: list[RealtimePacedAdapter] = []

    def worker(index: int) -> None:
        clip = clips[index]
        base = VideoFileAdapter(
            source_id=f"rec-{index + 1:02d}",
            path=clip,
            source_type="camera",
            zone=f"zone-{index + 1}",
            target_fps=args.fps,
            start_time=start_time,
            max_frames=max_frames,
        )
        paced = RealtimePacedAdapter(base, fps=args.fps)
        paced_adapters.append(paced)
        pipeline = _build_pipeline(cfg, detector, embedder, gallery, zones, policy)
        start_event.wait()
        try:
            results[index] = pipeline.run(
                [
                    SourceSpec(
                        adapter=paced,
                        zone=f"zone-{index + 1}",
                        profile="camera",
                    )
                ]
            )
        except Exception as exc:  # noqa: BLE001 - report worker failures in output
            errors[index] = f"{type(exc).__name__}: {exc}"

    threads = [
        threading.Thread(target=worker, args=(i,), name=f"source-{i}") for i in range(args.sources)
    ]
    for thread in threads:
        thread.start()
    time.sleep(0.1)
    rss_before = current_rss_mb()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    start_event.set()
    for thread in threads:
        thread.join()
    wall_s = time.perf_counter() - wall_start
    cpu_s = time.process_time() - cpu_start
    rss_after = current_rss_mb()

    per_source: list[dict[str, Any]] = []
    totals = {
        "frames_processed": 0,
        "frames_skipped_duplicate": 0,
        "faces_detected": 0,
        "quality_rejected": 0,
        "observations": 0,
        "decisions": 0,
        "anomalies": 0,
        "errors": 0,
        "late_frames": 0,
    }
    for index in range(args.sources):
        result = results[index]
        paced = paced_adapters[index] if index < len(paced_adapters) else None
        late = paced.late_frames if paced is not None else 0
        if result is None:
            entry: dict[str, Any] = {
                "source_id": f"rec-{index + 1:02d}",
                "clip": clips[index].name,
                "ok": False,
                "error": errors[index] or "no result",
                "late_frames": late,
            }
            totals["errors"] += 1
            per_source.append(entry)
            continue
        report = result.to_report()
        counts = report["counts"]
        healthy = all(item["ok"] for item in report["health"]) if report["health"] else True
        entry = {
            "source_id": f"rec-{index + 1:02d}",
            "clip": clips[index].name,
            "ok": healthy and errors[index] is None,
            "error": errors[index],
            "frames_processed": counts["frames_processed"],
            "faces_detected": counts["faces_detected"],
            "quality_rejected": counts["quality_rejected"],
            "observations": counts["observations"],
            "decisions": counts["decisions"],
            "late_frames": late,
            "health": report["health"],
            "use_stub": result.use_stub,
        }
        for key in (
            "frames_processed",
            "faces_detected",
            "quality_rejected",
            "observations",
            "decisions",
        ):
            totals[key] += int(counts[key])
        totals["anomalies"] += int(counts["anomalies"])
        totals["frames_skipped_duplicate"] += int(counts["frames_skipped_duplicate"])
        totals["late_frames"] += late
        if not entry["ok"]:
            totals["errors"] += 1
        per_source.append(entry)

    is_stub = args.backend == "stub"
    not_evidence = is_stub or args.synthetic_clips
    if is_stub:
        label = "not evidence (stub models)"
    elif args.synthetic_clips:
        label = "synthetic clips - CPU/RAM measurement only; not accuracy evidence"
    else:
        label = "measured run"
    cpu_count = os.cpu_count() or 1
    result_doc = {
        "measurement": "live_stream_cpu",
        "backend": args.backend,
        "not_evidence": not_evidence,
        "evidence_label": label,
        "hardware": hardware_info(),
        "model_versions": {"detector": detector.version, "embedder": embedder.version},
        "config_version": cfg.version,
        "target_fps_per_source": args.fps,
        "duration_requested_s": args.duration,
        "wall_s": round(wall_s, 3),
        "cpu_s": round(cpu_s, 3),
        "cpu_percent_of_one_core": round(100.0 * cpu_s / wall_s, 2) if wall_s > 0 else 0.0,
        "machine_cpu_percent": round(100.0 * cpu_s / (wall_s * cpu_count), 2)
        if wall_s > 0
        else 0.0,
        "cpu_count": cpu_count,
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
        "rss_delta_mb": round(rss_after - rss_before, 2),
        "rss_peak_mb": round(rss_mb(), 2),
        "sources": args.sources,
        "clips": clip_info,
        "totals": totals,
        "achieved_frames_per_s": round(totals["frames_processed"] / wall_s, 2)
        if wall_s > 0
        else 0.0,
        "per_source": per_source,
        "notes": [
            "One process, one pipeline per source; detector and embedder sessions shared.",
            "Gallery is empty; decisions exercise uncalibrated review path only.",
            "Clips are read from disk and paced to wall time, not a live camera/RTSP feed.",
        ],
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result_doc, indent=2), encoding="utf-8")
    print(json.dumps(result_doc, indent=2))
    return 0 if totals["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
