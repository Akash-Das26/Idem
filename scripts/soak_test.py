"""Soak test: continuous synthetic pipeline runs with RSS and error tracking.

Runs the pipeline repeatedly until the duration ends, sampling current RSS at a
fixed interval. Records machine specs and samples. Stub runs are labelled not
evidence. This script does not replace the unapproved 30-minute full-model gate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from idem.common.config import load_config  # noqa: E402
from idem.evaluation.report import hardware_info  # noqa: E402
from idem.ingestion.synthetic import SyntheticAdapter  # noqa: E402
from idem.pipeline.factory import build_pipeline  # noqa: E402
from idem.pipeline.single_stream import SourceSpec  # noqa: E402
from idem.telemetry.metrics import current_rss_mb, rss_mb  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=30.0)
    parser.add_argument("--seconds", type=float, default=None, help="overrides --minutes when set")
    parser.add_argument("--sources", type=int, default=6)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--frames-per-source-iteration", type=int, default=8)
    parser.add_argument("--sample-interval", type=float, default=5.0)
    parser.add_argument("--max-iterations", type=int, default=0, help="0 = time-bounded only")
    parser.add_argument("--max-rss-growth-pct", type=float, default=10.0)
    parser.add_argument("--backend", choices=["stub", "onnx"], default="stub")
    parser.add_argument("--out", default="eval/results/soak/soak.json")
    args = parser.parse_args(argv)

    duration_s = args.seconds if args.seconds is not None else args.minutes * 60.0
    if duration_s <= 0:
        print("duration must be > 0", file=sys.stderr)
        return 2
    if args.sources < 1 or args.frames_per_source_iteration < 1:
        print("--sources and --frames-per-source-iteration must be >= 1", file=sys.stderr)
        return 2
    if args.sample_interval <= 0:
        print("--sample-interval must be > 0", file=sys.stderr)
        return 2

    cfg = load_config()
    pipeline = build_pipeline(cfg, backend=args.backend)
    samples: list[dict[str, float]] = []
    totals = {
        "iterations": 0,
        "frames_processed": 0,
        "faces_detected": 0,
        "observations": 0,
        "decisions": 0,
        "anomalies": 0,
        "errors": 0,
        "unhealthy_sources": 0,
    }
    error_messages: list[str] = []

    def sample(now: float, label: str) -> None:
        samples.append({"t_s": round(now, 3), "rss_mb": round(current_rss_mb(), 2), "label": label})

    t0 = time.monotonic()
    deadline = t0 + duration_s
    rss_start = current_rss_mb()
    sample(0.0, "start")
    last_sample = t0
    warmup_done = False
    crashed = False
    while time.monotonic() < deadline:
        if args.max_iterations and totals["iterations"] >= args.max_iterations:
            break
        sources = [
            SourceSpec(
                adapter=SyntheticAdapter(
                    source_id=f"soak-{index + 1:02d}",
                    seed=index + 1,
                    n_frames=args.frames_per_source_iteration,
                    fps=args.fps,
                    source_type="file",
                    zone=f"soak-zone-{index + 1}",
                ),
                zone=f"soak-zone-{index + 1}",
                profile="camera",
            )
            for index in range(args.sources)
        ]
        try:
            result = pipeline.run(sources)
        except Exception as exc:  # noqa: BLE001 - soak records errors and stops cleanly
            totals["errors"] += 1
            if len(error_messages) < 10:
                error_messages.append(f"{type(exc).__name__}: {exc}")
            crashed = True
            break
        totals["iterations"] += 1
        totals["frames_processed"] += result.frames_processed
        totals["faces_detected"] += result.faces_detected
        totals["observations"] += len(result.observations)
        totals["decisions"] += len(result.decisions)
        totals["anomalies"] += len(result.anomalies)
        totals["unhealthy_sources"] += sum(1 for health in result.health if not health.ok)
        del result
        now = time.monotonic()
        if not warmup_done:
            # Reset the growth baseline after the first iteration so one-time
            # caches and allocations do not count as a leak.
            rss_start = current_rss_mb()
            samples[0]["label"] = "initial"
            samples.append(
                {"t_s": round(now - t0, 3), "rss_mb": round(rss_start, 2), "label": "baseline"}
            )
            warmup_done = True
            last_sample = now
        elif now - last_sample >= args.sample_interval:
            sample(now - t0, "interval")
            last_sample = now
    elapsed = time.monotonic() - t0
    rss_end = current_rss_mb()
    sample(elapsed, "end")
    growth_pct = ((rss_end - rss_start) / rss_start * 100.0) if rss_start > 0 else 0.0
    if not warmup_done:
        growth_pct = ((rss_end - rss_start) / rss_start * 100.0) if rss_start > 0 else 0.0

    is_stub = args.backend == "stub"
    label = (
        "not evidence (stub models)"
        if is_stub
        else "synthetic frames - stability measurement only; not accuracy evidence"
    )
    passed = (
        not crashed
        and totals["errors"] == 0
        and totals["unhealthy_sources"] == 0
        and growth_pct <= args.max_rss_growth_pct
    )
    result_doc: dict[str, Any] = {
        "measurement": "soak_test",
        "backend": args.backend,
        "not_evidence": True,
        "evidence_label": label,
        "hardware": hardware_info(),
        "config_version": cfg.version,
        "model_version": pipeline.model_version,
        "duration_requested_s": round(duration_s, 3),
        "duration_actual_s": round(elapsed, 3),
        "stopped_by_max_iterations": bool(
            args.max_iterations and totals["iterations"] >= args.max_iterations
        ),
        "sources": args.sources,
        "fps": args.fps,
        "frames_per_source_iteration": args.frames_per_source_iteration,
        "sample_interval_s": args.sample_interval,
        "rss_start_mb": round(rss_start, 2),
        "rss_end_mb": round(rss_end, 2),
        "rss_growth_pct": round(growth_pct, 2),
        "rss_growth_limit_pct": args.max_rss_growth_pct,
        "rss_peak_mb": round(rss_mb(), 2),
        "samples": samples,
        "totals": totals,
        "error_messages": error_messages,
        "passed": passed,
        "notes": [
            "Synthetic frames only; no personal data.",
            "RSS growth is measured from the sample after the first iteration.",
            "Short runs are smoke checks, not the unapproved 30-minute full-model gate.",
        ],
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result_doc, indent=2), encoding="utf-8")
    print(json.dumps(result_doc, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
