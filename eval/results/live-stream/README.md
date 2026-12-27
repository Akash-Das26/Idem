# Live-stream CPU measurement (Phase 5.2)

Script: `scripts/measure_live_cpu.py`. Output: `live_cpu.json`.

## Recorded run (2026-12-27)

Command (PowerShell or bash from repo root, after fetching models):

```bash
python scripts/make_demo_stream_clips.py \
  --image data/live_stream/portrait.jpg --out-dir data/live_stream/clips \
  --clips 6 --seconds 20
python scripts/measure_live_cpu.py --clips-dir data/live_stream/clips \
  --sources 6 --fps 4 --duration 15 --backend onnx --synthetic-clips \
  --out eval/results/live-stream/live_cpu.json
```

The clips were built from one generated synthetic portrait (a non-real person,
not committed) with a moving mark and per-frame noise so frame hashes differ.
The portrait and clips stay under gitignored `data/live_stream/`. This is a
**performance measurement on synthetic clips, not accuracy evidence**; no
real face, CCTV or RTSP footage was used.

- Machine: Windows 11 (10.0.26300), AMD64 (AMD Ryzen 7 8840HS class, 16 logical
  cores), Python 3.12.4, ONNX Runtime CPU, YuNet 2023mar + SFace 2021dec.
- Load: 6 recorded clips, one pipeline per source in one process, shared
  detector/embedder sessions, 4 fps per source, 15 s targeted (60 frames per
  source; 360 frames total). Clips were paced to wall time by
  `RealtimePacedAdapter`; gallery was empty (uncalibrated path).
- Wall time: 14.886 s; achieved 24.18 frames/s; late frames: 0; errors: 0.
- Faces detected: 360/360; observations: 360; decisions: 36; quality rejected: 0.
- Process CPU time: 43.734 s = 293.79% of one core = 18.36% of the 16-core
  machine.
- RSS: 168.29 MB before, 313.47 MB after, +145.18 MB; peak RSS 433.93 MB
  (includes shared ONNX Runtime allocations after warm-up).
- Gate reading: RAM < 800 MB passed in this short run. CPU gate target is
  "CPU < 70%" without a stated denominator; this run used 18.36% of the machine
  (293.79% of one core). It is a 15 s synthetic run, not the 30-minute
  full-model soak gate. Per-source detail and full hardware fields are in
  `live_cpu.json`.

The script exits non-zero if a worker errors or if a clip is too short for the
requested duration. Without `--synthetic-clips`, the label becomes
"measured run" and `not_evidence` is false (unless the stub backend is used).
