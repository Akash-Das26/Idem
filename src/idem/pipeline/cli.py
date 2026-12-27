"""Command line interface: single-source demo and multi-source demo.

Examples:
    python -m idem.pipeline.cli demo --synthetic --backend stub
    python -m idem.pipeline.cli demo --source data/clip.mp4 --backend onnx \
        --gallery data/gallery --consent --calibration calibration.json
    python -m idem.pipeline.cli multi --synthetic --backend stub
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from idem.common.config import AppConfig, load_config, load_sources
from idem.common.errors import ConfigError, ModelMissingError
from idem.ingestion.file_adapter import DroneRecordedAdapter, ImageFolderAdapter, VideoFileAdapter
from idem.ingestion.synthetic import SyntheticAdapter, synthetic_image
from idem.pipeline.enrollment import embed_frame, enroll_from_folder
from idem.pipeline.factory import build_pipeline
from idem.pipeline.single_stream import PipelineResult, SingleStreamPipeline, SourceSpec
from idem.storage.sqlite_store import ENV_KEY, SqliteStore, TemplateCipher


def _print_result(result: PipelineResult, *, as_json: bool, json_out: str | None) -> None:
    report = result.to_report()
    if json_out:
        out = Path(json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if as_json:
        print(json.dumps(report, indent=2))
        return
    label = (
        "EVIDENCE: NOT EVIDENCE (stub models; placeholder outputs only)"
        if result.use_stub
        else "EVIDENCE: measured run"
    )
    print(label)
    c = report["counts"]
    print(
        f"frames={c['frames_processed']} dup_skipped={c['frames_skipped_duplicate']} "
        f"faces={c['faces_detected']} quality_rejected={c['quality_rejected']} "
        f"observations={c['observations']} decisions={c['decisions']} anomalies={c['anomalies']}"
    )
    for decision in report["decisions"]:
        print(
            f"  decision {decision['source_id']} track={decision['track_id']} "
            f"state={decision['primary_outcome']} reason={decision['reason_code']} "
            f"candidate={decision['candidate_identity_id']} top={decision['top_score']} "
            f"review={decision['review_required']}"
        )
    for anomaly in report["anomalies"]:
        print(
            f"  anomaly {anomaly['rule_id']} severity={anomaly['severity']} "
            f"review={anomaly['review_status']}: {anomaly['explanation']}"
        )
    for health in report["health"]:
        print(
            f"  source {health['source_id']} ok={health['ok']} frames={health['frames_emitted']} "
            f"dup_skipped={health['duplicates_skipped']} msg={health['message']}"
        )


def _open_store(db: str | None) -> SqliteStore | None:
    if not db:
        return None
    cipher = None
    if os.environ.get(ENV_KEY):
        cipher = TemplateCipher()
    return SqliteStore(db, cipher=cipher)


def _enroll_synthetic(pipeline: SingleStreamPipeline, identity_id: str) -> None:
    image = synthetic_image(seed=1)
    vectors = embed_frame(pipeline, image)
    if not vectors:
        raise RuntimeError("synthetic enrollment produced no usable face")
    pipeline.gallery.enroll(
        identity_id,
        np.stack(vectors),
        actor="demo-cli",
        model_version=pipeline.embedder.version,
        consent_recorded=True,  # synthetic data only; contains no real person
    )


def _make_adapter(path: Path, args: argparse.Namespace, source_id: str | None = None) -> Any:
    sid = source_id or args.source_id
    source_type = args.source_type
    if path.is_dir():
        return ImageFolderAdapter(
            sid,
            path,
            source_type=source_type,
            zone=args.zone,
            fps=args.fps,
            data_origin=args.data_origin,
        )
    if path.is_file():
        if source_type == "drone":
            return DroneRecordedAdapter(
                sid, path, zone=args.zone, target_fps=args.fps, data_origin=args.data_origin
            )
        return VideoFileAdapter(
            sid,
            path,
            source_type=source_type,
            zone=args.zone,
            target_fps=args.fps,
            data_origin=args.data_origin,
        )
    raise FileNotFoundError(f"source not found: {path}")


def _build(args: argparse.Namespace) -> tuple[AppConfig, SingleStreamPipeline]:
    cfg = load_config(args.config) if args.config else load_config()
    store = _open_store(getattr(args, "db", None))
    pipeline = build_pipeline(
        cfg,
        backend=args.backend,
        calibration_path=getattr(args, "calibration", None),
        link_calibration_path=getattr(args, "link_calibration", None),
        store=store,
        adaptive_sampling=not getattr(args, "no_adaptive", False),
    )
    return cfg, pipeline


def cmd_demo(args: argparse.Namespace) -> int:
    cfg, pipeline = _build(args)
    if args.gallery:
        if not args.consent:
            print("ERROR: gallery enrollment requires --consent", file=sys.stderr)
            return 2
        enroll_from_folder(
            pipeline,
            args.gallery,
            actor="demo-cli",
            consent_recorded=True,
            profile_name=args.profile,
        )
    if args.synthetic:
        if args.enroll_synthetic:
            _enroll_synthetic(pipeline, args.enroll_synthetic)
        adapter: Any = SyntheticAdapter(
            source_id=args.source_id,
            seed=1,
            n_frames=args.frames,
            source_type=args.source_type,
            zone=args.zone,
            fps=args.fps,
            data_origin=args.data_origin,
        )
    elif args.source:
        adapter = _make_adapter(Path(args.source), args)
    else:
        print("ERROR: give --source PATH or --synthetic", file=sys.stderr)
        return 2
    spec = SourceSpec(
        adapter=adapter, zone=args.zone, profile=args.profile, data_origin=args.data_origin
    )
    result = pipeline.run([spec])
    _print_result(result, as_json=args.json, json_out=args.json_out)
    return 0


def cmd_multi(args: argparse.Namespace) -> int:
    cfg, pipeline = _build(args)
    sources_cfg = load_sources(args.sources)
    specs: list[SourceSpec] = []
    for index, entry in enumerate(sources_cfg.sources):
        path = Path(args.root) / entry.source_id if args.root else None
        if args.synthetic or path is None or not path.exists():
            adapter: Any = SyntheticAdapter(
                source_id=entry.source_id,
                seed=index + 1,
                n_frames=args.frames,
                source_type=entry.source_type,
                zone=entry.zone,
                fps=args.fps,
            )
        elif path.is_dir():
            adapter = ImageFolderAdapter(
                entry.source_id,
                path,
                source_type=entry.source_type,
                zone=entry.zone,
                fps=args.fps,
            )
        else:
            if entry.source_type == "drone":
                adapter = DroneRecordedAdapter(
                    entry.source_id, path, zone=entry.zone, target_fps=args.fps
                )
            else:
                adapter = VideoFileAdapter(
                    entry.source_id,
                    path,
                    source_type=entry.source_type,
                    zone=entry.zone,
                    target_fps=args.fps,
                )
        specs.append(SourceSpec(adapter=adapter, zone=entry.zone, profile=entry.profile))
    result = pipeline.run(specs)
    _print_result(result, as_json=args.json, json_out=args.json_out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="idem", description="Idem pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", default=None)
        p.add_argument("--backend", choices=["stub", "onnx"], default="stub")
        p.add_argument("--calibration", default=None)
        p.add_argument("--link-calibration", default=None)
        p.add_argument("--db", default=None)
        p.add_argument("--json", action="store_true")
        p.add_argument("--json-out", default=None)
        p.add_argument("--no-adaptive", action="store_true", default=False)
        p.add_argument("--fps", type=float, default=4.0)

    demo = sub.add_parser("demo", help="single-stream demo")
    add_common(demo)
    demo.add_argument("--source", default=None, help="image folder or video file")
    demo.add_argument("--synthetic", action="store_true", help="use synthetic frames")
    demo.add_argument("--frames", type=int, default=6)
    demo.add_argument("--source-id", default="file-camera-01")
    demo.add_argument(
        "--source-type", choices=["camera", "drone", "file", "unknown"], default="file"
    )
    demo.add_argument("--profile", choices=["camera", "drone"], default="camera")
    demo.add_argument("--zone", default="test-zone")
    demo.add_argument("--data-origin", default="development")
    demo.add_argument("--gallery", default=None, help="folder with one subfolder per identity")
    demo.add_argument("--consent", action="store_true", help="confirm consent for enrollment")
    demo.add_argument("--enroll-synthetic", default=None, metavar="IDENTITY")
    demo.set_defaults(func=cmd_demo)

    multi = sub.add_parser("multi", help="multi-source demo")
    add_common(multi)
    multi.add_argument("--sources", default="configs/sources.yaml")
    multi.add_argument("--root", default=None, help="folder with one subfolder per source_id")
    multi.add_argument("--synthetic", action="store_true")
    multi.add_argument("--frames", type=int, default=4)
    multi.set_defaults(func=cmd_multi)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigError, ModelMissingError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
