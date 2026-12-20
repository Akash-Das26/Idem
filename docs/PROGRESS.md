# Progress

**Status (2026-12-20):** S1–S6 implementation, local verification and clean-clone Colab CPU verification are complete. Stage-1 evaluation ran on a 2,000-identity CelebA aligned subset (39,632 images; not the full benchmark): the baseline **fails the primary FNMR gate** (13.76% at FMR=1e-3 vs <= 5%) while passing open-set rank-1 (91.65%), latency p95 (24.05 ms), RAM, footprint and throughput targets. The full 10,177-identity run, LFW sanity benchmark, consented-set evaluation and GPU fine-tune are not done; the fine-tune script and notebook are ready but **BLOCKED_ON_USER** on owner approval and GPU access. No deployed model exists.

## Checklist

- [x] S1 Foundation: repo skeleton, configs, contracts, CI, pinned models (`models/MODELS.lock`), model card, docs.
- [x] S2 Single-stream MVP (CPU): file/folder/video/synthetic adapters; YuNet; quality gate; 5-point alignment; SFace; cosine matcher; pure 1:N decision policy; CLI demo. Uncalibrated thresholds emit `uncertain` with reason `uncalibrated`.
- [x] S3 Evaluation loop (development benchmark run on a CelebA subset)
  - [x] seeded identity-disjoint splits, pair generation, scoring, metrics (FMR/FNMR, ROC/DET, rank-k, DIR@FAR, bootstrap CI)
  - [x] calibration from validation pairs only; threshold version output
  - [x] degradation functions (camera and drone-like)
  - [x] ONNX CPU benchmark on target machine
  - [x] synthetic harness self-test (labelled not evidence)
  - [x] dataset terms recorded in `docs/DATASET_TERMS.md` (CelebA confirmed; LFW unclear/skipped)
  - [x] face evaluation runner: detection → quality gate → alignment → embedding with saved faces, resume support, 8 robustness slices, 40-attribute fairness, error analysis, sanity checks, plots and REPORT.md
  - [x] Stage-1 run `subset2000-v1` (2,000/10,177 identities, seed 99; splits 1,379/282/339): outputs in `eval/results/celeba-subset2000-v1/`
  - [x] consented-set tooling: `scripts/ingest_consented.py`, `scripts/delete_consented.py`, `docs/CONSENT_TEMPLATE.md`
  - [x] resumable fine-tune script/notebook prepared (`scripts/finetune_mobilefacenet.py`, `notebooks/idem_finetune_colab.ipynb`); not run
  - [ ] BLOCKED_ON_USER: full-dataset and unaligned-original run; LFW decision; GPU fine-tune approval
- [x] S4 Multi-camera: 6 source specs, shared gallery, IoU tracking + quality-weighted aggregation, cross-source linking (non-transitive), source-health monitor, adaptive sampling, duplicate/backpressure counters, per-source isolation.
- [x] S5 Drone adapter: recorded-only adapter with mobile metadata, stricter drone quality profile, clock-offset/out-of-order time handling, drone degradations defined.
- [x] S6 Anomaly layer, dashboard, hardening: rules AN-01..AN-05 with exclusion gate and explanations, review queue, FastAPI roles, hash-chained audit log, encrypted SQLite templates, retention purge, tests, docs. 30-min soak not run.
- [x] Path C hostel: design only in `docs/12_hostel_biometric_design.md`; not implemented.

## Gate results (latest)

Measured on CelebA aligned subset `subset2000-v1`: 2,000/10,177 identities (seed 99), 39,632 images, test 6,567 images, 6,000 genuine + 6,000 impostor pairs per split. Report: `eval/results/celeba-subset2000-v1/REPORT.md`. These are development-benchmark numbers on celebrity stills (possible pretraining overlap) and do not prove transfer to CCTV, hostel or drone data.

| Gate | Target | Measured | Status |
|---|---|---|---|
| Verification FNMR @ FMR=1e-3 | <= 5% on held-out quality-passing test pairs | **13.76%** (95% CI 11.30–16.38%, ROC threshold); FNMR@1e-2 9.29%, @1e-4 18.02%; frozen validation threshold 0.371719 gives test FMR 0.134%, FNMR 13.00% | **FAIL** |
| Open-set rank-1 | >= 90% on quality-passing probes | 91.65% (4,985 known probes, 271 gallery identities); rank-5 94.80%; unknown-probe FAR at frozen threshold 26.96% (warning); DIR@FAR=1e-3 79.18% | **PASS** (unknown FAR flagged) |
| Latency p95 (CPU) | <= 80 ms/face detect-to-decision | 24.052 ms p95 (p50 21.185 ms; 200 faces, single process, 2 ORT threads, Ryzen 7 8840HS) | PASS |
| Matching at 10k gallery | <= 5 ms | 0.02 ms p95, 0.018 ms p50 (pre-normalized matmul, `eval/results/bench/bench.json`) | PASS |
| Throughput 6 sources @ 4 fps | CPU < 70%, RAM < 800 MB | Single-process capacity estimate 46.10 faces/s vs 24 required (clean extraction 45.97 images/s with 10 workers; excludes tracking/DB/network); RSS 283.91 MB on probe; sustained live-stream CPU not measured | PASS (estimate; sustained not measured) |
| Model footprint FP32 | <= 40 MB | 38.929 MB (YuNet 0.233 + SFace 38.696) | PASS |
| Detection and quality stats | Report failures and rejection | Detection failures 19/39,632 (0.048%; test 4/6,567 = 0.061%); quality rejection 0.16% overall, 0.152% test | REPORTED |
| Robustness slices | Per-slice report, none omitted | 8 synthetic slices measured; 7 flagged weak: gaussian_blur (FNMR 28.45%, quality rejection 8.16%), occlusion (29.08%, 2.54%), motion_blur (19.47%, FMR 1.65%), downscale_0.5 (15.22%), brightness_contrast (14.80%), rotate_10 (13.33%), perspective (12.60%); jpeg_q25 15.97% not flagged | REPORTED / weak |
| Fairness slices | Per-attribute report; >1.5x overall flagged | 40 attributes; 15 flagged groups (coarse labels; e.g. Blurry FNMR 20.54%, Arched_Eyebrows FMR 0.277%) | REPORTED (indicative only) |
| Sanity checks (Section 5) | All applicable checks pass | 7 passed, 0 failed, 1 skipped (LFW: official site unreachable, terms unclear) | PASS (1 skipped) |
| Calibration | Fit on validation only; test touched once | Thresholds fit on 5,987 genuine / 5,986 impostor val pairs; test 5,983/5,980; frozen threshold 0.371719; margin 0.1 | PASS (procedure) |
| INT8 footprint/accuracy | <= 15 MB; FNMR drop <= 1% abs | Not produced (needs a gate pass and separate quantisation run) | NOT STARTED |
| Stability 30-min soak | No crash; RSS growth <= 10% | Not run; 6-source synthetic stub run functional | NOT MEASURED |
| Anomaly layer | Recall >= 90%; benign false-alert <= 5% | Synthetic scenario: recall 1.0 (5/5), false-alert 0.0 | PASS (synthetic scenario) |
| Security | Encrypted templates, audit chain verifies, no raw frames, tests pass | 135 tests pass; tamper tests pass; no raw frames by default | PASS |

## Attempts log

| Date | Item | Attempt | Result |
|---|---|---|---|
| 2026-12-18 | Benchmark matching at 10k | 1st run (50 samples, matrix re-normalized per query) | p95 ~6.0 ms, over 5 ms target |
| 2026-12-18 | Benchmark matching at 10k | 2nd run (pre-normalized gallery matmul, warm-up, 200 samples) | p95 0.02 ms; pass |
| 2026-12-18 | ONNX demo on synthetic shapes | Ran YuNet + SFace on synthetic drawings | 0 faces detected (expected); models load and embedder runs; real face detection needs approved face data |
| 2026-12-19 | Clean-clone Colab CPU verification | Ran checks, tests, demos, scenario, synthetic harness and benchmark on Colab 2-vCPU Xeon (Python 3.13, ONNX Runtime 1.32.0) | All functional checks pass. Efficiency: matching @ 10k p95 0.637 ms PASS; RSS 231.86 MB PASS; detect-to-decision p95 89.326 ms and capacity 11.19 faces/s MISS the 80 ms and 24 faces/s targets on 2 vCPU. Output: `eval/results/colab/bench.json`; details: `docs/RUN_ON_CLOUD.md` |
| 2026-12-19 | CelebA access and terms | Official CUHK Google Drive returned quota/401; Kaggle mirror used for images/attributes (allowed by instructions); identity and partition files from Internet Archive with official MD5 match; aligned images only (disk limit) | Access confirmed; terms recorded in `docs/DATASET_TERMS.md`; LFW skipped |
| 2026-12-19 | Stage-1 development evaluation (attempt 1, baseline YuNet + SFace) | 2,000-identity subset, 39,632 images; validation-fitted thresholds, frozen test; 8 robustness slices; 40 fairness attributes; sanity checks | FNMR@FMR=1e-3 13.76% FAIL (target <= 5%); open-set rank-1 91.65% PASS; latency/RAM/footprint/throughput PASS; 7/8 slices weak; 15 groups flagged; sanity 7 pass, 1 skipped. Report: `eval/results/celeba-subset2000-v1/REPORT.md` |
| 2026-12-19 | Remedy attempt 1: alignment/quality/preprocessing bug check | Parity vs OpenCV (cosine 0.9999991), embedding determinism (max diff 0.0), leakage check (0), shuffled labels (FNMR 0.996 / FMR 0.0035) | No pipeline bug found; miss is a model/domain limit. Next remedies: detector/input settings or SCRFD, per-profile calibration, MobileFaceNet + ArcFace fine-tune (scripted, BLOCKED_ON_USER on approval and GPU), then INT8 |

## NEXT ACTIONS FOR USER

1. Review the Stage-1 report (`eval/results/celeba-subset2000-v1/REPORT.md`) and `docs/MODEL_CARD.md`: the primary FNMR gate is missed, so do not deploy the baseline.
2. Decide on the next remedy: approve the GPU fine-tune (run `notebooks/idem_finetune_colab.ipynb` on Colab/Kaggle T4), and/or ask for a detector/SCRFD and per-profile calibration attempt.
3. Decide whether LFW needs to be included despite the unclear terms and unreachable official site (currently skipped, D-27).
4. Decide whether to free disk / obtain unaligned originals and run the full 10,177-identity split; the current result is a 2,000-identity subset only.
5. Review the calibration (threshold 0.371719, margin 0.1) and the open-set unknown-probe FAR 26.96% / 12.45% uncertain decisions; name an approver (D-05) before any candidate-search use.
6. For consented pilots, use `docs/CONSENT_TEMPLATE.md`, `scripts/ingest_consented.py` and `scripts/delete_consented.py`; complete the privacy review in `docs/02_lawful_use_privacy_plan.md`.
7. Approve INT8 quantisation and the 30-minute soak only after the accuracy gate passes.
