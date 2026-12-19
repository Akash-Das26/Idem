# Progress

**Status:** S1–S6 implementation, local verification and clean-clone Colab CPU verification complete; Stage-1 real-face evaluation is BLOCKED_ON_USER (dataset license/approval). No real personal data was downloaded or used.

## Checklist

- [x] S1 Foundation: repo skeleton, configs, contracts, CI, pinned models (`models/MODELS.lock`), model card, docs.
- [x] S2 Single-stream MVP (CPU): file/folder/video/synthetic adapters; YuNet; quality gate; 5-point alignment; SFace; cosine matcher; pure 1:N decision policy; CLI demo. Uncalibrated thresholds emit `uncertain` with reason `uncalibrated`.
- [ ] S3 Evaluation loop (local tooling complete; real-data run blocked)
  - [x] seeded identity-disjoint splits, pair generation, scoring, metrics (FMR/FNMR, ROC/DET, rank-k, DIR@FAR, bootstrap CI)
  - [x] calibration from validation pairs only; threshold version output
  - [x] degradation functions (camera and drone-like)
  - [x] ONNX CPU benchmark on target machine
  - [x] synthetic harness self-test (labelled not evidence)
  - [ ] BLOCKED_ON_USER: license screen + approved CelebA access; create embeddings `.npz` and run `scripts/run_eval.py --npz ...`
- [x] S4 Multi-camera: 6 source specs, shared gallery, IoU tracking + quality-weighted aggregation, cross-source linking (non-transitive), source-health monitor, adaptive sampling, duplicate/backpressure counters, per-source isolation.
- [x] S5 Drone adapter: recorded-only adapter with mobile metadata, stricter drone quality profile, clock-offset/out-of-order time handling, drone degradations defined.
- [x] S6 Anomaly layer, dashboard, hardening: rules AN-01..AN-05 with exclusion gate and explanations, review queue, FastAPI roles, hash-chained audit log, encrypted SQLite templates, retention purge, tests, docs. 30-min soak not run.
- [x] Path C hostel: design only in `docs/12_hostel_biometric_design.md`; not implemented.

## Gate results (latest)

| Gate | Target | Measured | Status |
|---|---|---|---|
| Verification FNMR @ FMR=1e-3 | <= 5% on held-out face pairs | Not measured on face data. Synthetic harness: 0.0 (not evidence) | BLOCKED (dataset approval) |
| Open-set rank-1 | >= 90% on quality-passing probes | Not measured on face data. Synthetic harness: 1.0 (not evidence) | BLOCKED (dataset approval) |
| Latency p95 (CPU) | <= 80 ms/face detect-to-decision | 28.88 ms (YuNet 13.44 ms + SFace 15.44 ms, 1 face, synthetic input, 2 ORT threads, Ryzen 7 8840HS) | PASS (stage latency) |
| Matching at 10k gallery | <= 5 ms | 0.02 ms p95, 0.018 ms p50 (pre-normalized matmul) | PASS |
| Throughput 6 sources @ 4 fps | CPU < 70%, RAM < 800 MB | Estimated capacity 34.6 faces/s vs 24 required (excludes tracking/IO); RSS 278.75 MB; sustained live-stream CPU not measured | PARTIAL |
| Model footprint FP32 | <= 40 MB | 38.93 MB (YuNet 0.233 + SFace 38.696) | PASS |
| INT8 footprint/accuracy | <= 15 MB; FNMR drop <= 1% abs | Not produced (blocked on real validation data) | NOT STARTED |
| Robustness slices | Per-slice report, none omitted | Tools exist; no real-data slices | NOT MEASURED |
| Stability 30-min soak | No crash; RSS growth <= 10% | Not run; 6-source synthetic stub run functional | NOT MEASURED |
| Anomaly layer | Recall >= 90%; benign false-alert <= 5% | Synthetic scenario: recall 1.0 (5/5), false-alert 0.0 | PASS (synthetic scenario) |
| Calibration | Fit on validation only; test touched once | Harness follows this; real calibration pending data | PARTIAL / BLOCKED |
| Security | Encrypted templates, audit chain verifies, no raw frames, tests pass | 122 tests pass; tamper tests pass; no raw frames by default | PASS |

## Attempts log

| Date | Item | Attempt | Result |
|---|---|---|---|
| 2026-12-18 | Benchmark matching at 10k | 1st run (50 samples, matrix re-normalized per query) | p95 ~6.0 ms, over 5 ms target |
| 2026-12-18 | Benchmark matching at 10k | 2nd run (pre-normalized gallery matmul, warm-up, 200 samples) | p95 0.02 ms; pass |
| 2026-12-18 | ONNX demo on synthetic shapes | Ran YuNet + SFace on synthetic drawings | 0 faces detected (expected); models load and embedder runs; real face detection needs approved face data |
| 2026-12-19 | Clean-clone Colab CPU verification | Ran checks, tests, demos, scenario, synthetic harness and benchmark on Colab 2-vCPU Xeon (Python 3.13, ONNX Runtime 1.32.0) | All functional checks pass. Efficiency: matching @ 10k p95 0.637 ms PASS; RSS 231.86 MB PASS; detect-to-decision p95 89.326 ms and capacity 11.19 faces/s MISS the 80 ms and 24 faces/s targets on 2 vCPU. Output: `eval/results/colab/bench.json`; details: `docs/RUN_ON_CLOUD.md` |

## NEXT ACTIONS FOR USER

1. Complete the license screen for CelebA (`docs/DATASET_TERMS.md`) and decide whether to use it.
2. Provide an approved embeddings export (`.npz` with `embeddings`, `identities`, `image_ids`) or consented test clips, then run:
   `python scripts/run_eval.py --npz <file>.npz --out eval/results/celeba --model-version sface-2021dec@0ba9fbfa --dataset celeba`
3. Review the generated calibration.json in the evaluation output folder, then run the demo with `--calibration` on approved clips.
4. Decide on a 30-minute soak run and INT8 quantization once real validation data exists.
5. For Stage 2–4 data collection, complete the legal/privacy review items in `docs/02_lawful_use_privacy_plan.md`.
