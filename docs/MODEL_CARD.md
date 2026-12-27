# Model Cards

Two baseline components are pinned in `models/MODELS.lock`. A Stage-1 development evaluation ran on the full 10,177-identity CelebA aligned dataset on 2026-12-20 (`eval/results/celeba-full10177-v1/REPORT.md`, 202,599 images): the baseline **misses two accuracy gates** (FNMR 10.23% at FMR=1e-3 vs <= 5%; open-set rank-1 89.18% vs >= 90%) while passing latency, RAM, footprint and throughput targets. An earlier 2,000-identity subset archive (`eval/results/celeba-subset2000-v1/REPORT.md`) holds the 8 robustness slices. These are development-benchmark numbers on celebrity stills and may be optimistic (possible pretraining overlap). No unaligned-original run, LFW sanity run, consented-set run or deployed model exists. Benchmark timings below are measured on the stated machine; they are not accuracy claims.

## Model Card: detector — YuNet 2023mar

- Component: detector
- Model name and version: YuNet, OpenCV Zoo `face_detection_yunet_2023mar.onnx`
- `model_version` in observations: `yunet-2023mar@8f2383e4`
- Status: baseline selected (D-14); challenger SCRFD-500M not evaluated
- Date: 2026-12-18

### Source and license
- Upstream source: OpenCV Zoo (`https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet`), derived from libfacedetection.train
- License: Apache-2.0 (OpenCV Zoo); YuNet upstream model MIT (libfacedetection). See `models/MODELS.lock`
- SHA256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- Are weights redistributed in the repo? No. `*.onnx` is gitignored; fetch with `scripts/fetch_models.py`.

### Inputs and outputs
- Input: BGR image resized to fixed 640×640 (2023mar ONNX has static input shape), float32 NCHW, scale 1.0, mean 0
- Output: face boxes, 5 landmarks (right eye, left eye, nose, right mouth corner, left mouth corner), confidence `sqrt(cls*obj)`
- Post-process: confidence threshold 0.6, NMS IoU 0.3, max 10 faces, boxes/landmarks mapped back to source frame
- Runtime: ONNX Runtime CPU, `intra_op_num_threads=2` default
- Model size: 0.233 MB

### Intended use
- Path: A multi-camera, B multi-drone (shared pipeline), C hostel (reuse after separate validation)
- Role: face detection for alignment and quality gate
- Data domains validated on: none yet (no real-face evaluation run)

### Evaluation summary (measured only)
| Metric | Value | Dataset/split | Machine | Run ID |
|---|---|---|---|---|
| Detect latency p50 / p95 | 9.936 ms / 13.439 ms | synthetic 320×240 image | Ryzen 7 8840HS, 16 logical cores, CPU | `eval/results/bench/bench.json` |
| Detection failure rate | 0.068% (138 no-face / 202,599 images; test split 0.063%) | Full CelebA aligned dataset, 10,177 identities | Ryzen 7 8840HS, CPU | `eval/results/celeba-full10177-v1/` |

### Limitations and known failure modes
- Trained for faces roughly 10×10 to 300×300 px; small or heavily blurred faces may be missed.
- Fixed 640×640 input stretches non-square frames; boxes are mapped back.
- Detection failure was measured only on CelebA aligned stills (0.068% no-face overall, 0.063% on the test split). Unaligned scenes, CCTV, drone footage and demographics are not measured.
- On subset synthetic degradations the quality gate / pipeline rejected more images for gaussian blur (8.16% test images) and occlusion (2.54%), with more no-face detections for occlusion (1.14%).

## Model Card: embedder — SFace 2021dec

- Component: embedder
- Model name and version: SFace, OpenCV Zoo `face_recognition_sface_2021dec.onnx`
- `model_version` in observations: `sface-2021dec@0ba9fbfa`
- Status: baseline selected (D-14); MobileFaceNet/ArcFace training not started (random init by default, optional licence-screened pretrained init)
- Date: 2026-12-18

### Source and license
- Upstream source: OpenCV Zoo (`https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface`); MobileFaceNet instance trained with SFace loss
- License: Apache-2.0 (OpenCV Zoo / OpenCV). See `models/MODELS.lock`
- SHA256: `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`
- Redistribution: not in repo; fetched by `scripts/fetch_models.py`.

### Inputs and outputs
- Input: aligned BGR crop (112×112) from the 5-point similarity transform; converted to RGB float32 NCHW, scale 1.0, mean 0
- Output: 128-d vector, L2-normalized float32
- Runtime: ONNX Runtime CPU
- Model size: 38.696 MB

### Intended use
- Path: A/B re-identification and C hostel verification (separate gallery, thresholds)
- Data domains validated on: none yet

### Evaluation summary (measured only)
| Metric | Value | Dataset/split | Machine | Run ID |
|---|---|---|---|---|
| Embed latency p50 / p95 | 11.866 ms / 15.443 ms | synthetic 112×112 crop | Ryzen 7 8840HS, 16 logical cores, CPU | `eval/results/bench/bench.json` |
| Matching 10k gallery p50 / p95 | 0.018 ms / 0.02 ms | 10k random 128-d templates | same | `eval/results/bench/bench.json` |
| Verification FNMR @ FMR=1e-3 (quality-passing test pairs, ROC) | **10.23%** (95% CI 8.96–11.39%) — misses <= 5% gate | Full CelebA aligned dataset (10,177 identities), 5,980 genuine / 5,978 impostor test pairs | Ryzen 7 8840HS, CPU | `eval/results/celeba-full10177-v1/` |
| Verification FNMR @ FMR=1e-2 / 1e-4 | 6.79% / 12.36% | same | same | same |
| Frozen validation threshold operating point | threshold 0.377642, margin 0.08; test FMR 0.067% (95% CI 0.016–0.149%), test FNMR 10.54% (9.28–11.71%) | validation 5,973/5,969 pairs; test 5,980/5,978 pairs | same | same |
| Open-set Rank-1 / Rank-5 | **89.18%** / 92.80% (22,796 known probes, 1,205 gallery identities) — misses >= 90% gate | Full CelebA aligned test split | same | same |
| Open-set unknown-probe FAR at frozen threshold | **60.53%** (1,790/2,957 unknown probes) — safety warning | same | same | same |
| Open-set DIR@FAR=1e-3 | 8.89% | same | same | same |
| 1:N decision outcomes (all 28,877 non-gallery test images) | match 64.65%, no_match 11.60%, uncertain 23.57%, insufficient_quality 0.18%; match precision 98.03% | same | same | same |
| Detect-to-decision latency p95 | 28.18 ms (p50 23.52 ms, 200 test images, 2 ORT threads, spawned single-process probe) | evaluation test sample | same | same |
| Peak process RAM / model footprint | 488.30 MB / 38.929 MB | isolated single-process probe / FP32 ONNX files | same | same |

### Limitations and known failure modes
- **Two accuracy gates missed:** FNMR at FMR=1e-3 is 10.23% on the full CelebA aligned dataset (target <= 5%) and open-set rank-1 is 89.18% (target >= 90%). The baseline is not selected for deployment; training MobileFaceNet + ArcFace is blocked on owner approval and GPU access (script and notebook are ready; random init by default, optional licence-screened pretrained init; local machine has no GPU).
- Accuracy on unaligned in-the-wild CelebA originals, CCTV, drone or hostel imagery is not measured. Do not infer performance across domains.
- Pretraining leakage risk: SFace was pretrained on a large celebrity-web dataset that may overlap CelebA; identity-disjoint splits protect only our calibration/evaluation, so these numbers may be optimistic.
- Open-set unknown-probe FAR at the verification threshold is 60.53% before the margin rule. The all-image 1:N policy produced 64.65% matches with 98.03% precision and 23.57% uncertain outcomes, but unknown-probe handling still needs review before any candidate-search use.
- Fairness is indicative only: 10 flags across 9 groups exceeded 1.5x the overall FNMR or FMR on coarse CelebA labels; no demographic fairness claim is made.
- Robustness is synthetic only on the subset archive: 7 of 8 degradation slices were flagged weak (e.g. gaussian blur FNMR 28.45%, occlusion 29.08%, motion blur FNMR 19.47% and FMR 1.65%); the full run skipped robustness slices and no real camera/CCTV/drone condition was measured.
- LFW sanity benchmark was skipped (official site unreachable; terms unclear). INT8 quantization and 30-minute soak are not run.
- Embeddings from different `model_version`s must never be compared; gallery filters by embedder version.

## Placeholder stub models

`StubDetector` and `StubEmbedder` (`model_version = "stub-0.0.0"`, `provenance.is_stub = true`) exist only for tests and the stub demo. Placeholder outputs carry no accuracy, speed or fitness claim. Reports using them are labelled **"not evidence"**.
