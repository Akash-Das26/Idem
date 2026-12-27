# Soak test smoke runs (Phase 5.3)

Script: `scripts/soak_test.py`. Outputs: `soak_stub_60s.json`,
`soak_onnx_60s.json`.

## Recorded runs (2026-12-27, machine specs in each JSON)

Commands:

```bash
python scripts/soak_test.py --minutes 1 --backend onnx --sources 6 \
  --sample-interval 10 --out eval/results/soak/soak_onnx_60s.json
python scripts/soak_test.py --minutes 1 --backend stub --sources 6 \
  --sample-interval 10 --out eval/results/soak/soak_stub_60s.json
```

Machine: Windows 11 (10.0.26300), AMD64 (16 logical cores), Python 3.12.4.

| Run | Backend | Duration | Iterations | Frames | Decisions | Errors / unhealthy | RSS start → end | RSS growth | Peak RSS | Result |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `soak_onnx_60s.json` | onnx (synthetic frames, 0 faces) | 60.312 s | 125 | 6,000 | 0 | 0 / 0 | 172.39 → 172.77 MB | +0.22% | 183.39 MB | passed growth limit 10% |
| `soak_stub_60s.json` | stub | 60.016 s | 970 | 46,560 | 5,820 | 0 / 0 | 94.81 → 94.88 MB | +0.07% | 95.89 MB | passed growth limit 10% |

Both runs are **not evidence for accuracy**:

- The ONNX run uses synthetic frames that YuNet detects 0 faces in, so it
  exercises repeated loading, detection, tracker flush and error/RSS sampling
  but not the embedder or decisions.
- The stub run uses stub models (labelled not evidence) and exercises repeated
  decisions and memory tracking. Stub decisions are no longer added to the
  recent-observation store (only non-stub observations are eligible for
  cross-source linking), so the stub soak does not fill the 30-minute window
  with entries.

These are 60-second smoke checks of the script. The **30-minute full-model soak
gate** (6 sources at 4 fps with real ONNX faces, RSS growth <= 10%) was not run
and stays blocked until the accuracy gates pass. The script defaults to
`--minutes 30`, samples current RSS at `--sample-interval`, records per-interval
samples, and returns non-zero when errors, unhealthy sources or RSS growth over
the limit occur.
