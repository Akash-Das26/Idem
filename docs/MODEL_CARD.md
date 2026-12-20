# Model Cards

Two baseline components are pinned in `models/MODELS.lock`. A Stage-1 development evaluation ran on a 2,000-identity subset of CelebA aligned images on 2026-12-19 (`eval/results/celeba-subset2000-v1/REPORT.md`): the baseline **misses** the primary FNMR gate (13.76% at FMR=1e-3 vs <= 5%) while passing open-set rank-1, latency, RAM, footprint and throughput targets. These are development-benchmark numbers on celebrity stills and may be optimistic (possible pretraining overlap). No full-dataset run, LFW sanity run, consented-set run or deployed model exists. Benchmark timings below are measured on the stated machine; they are not accuracy claims.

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
| Detection failure rate | 0.048% (19 no-face / 39,632 images; test split 0.061%) | CelebA aligned subset, 2,000 identities | Ryzen 7 8840HS, CPU | `eval/results/celeba-subset2000-v1/` |

### Limitations and known failure modes
- Trained for faces roughly 10×10 to 300×300 px; small or heavily blurred faces may be missed.
- Fixed 640×640 input stretches non-square frames; boxes are mapped back.
- Detection failure was measured only on CelebA aligned stills (0.048% no-face, 0.061% on the test split). Unaligned scenes, CCTV, drone footage and demographics are not measured.
- On synthetic degradations the quality gate / pipeline rejected more images for gaussian blur (8.16% test images) and occlusion (2.54%), with more no-face detections for occlusion (1.14%).

## Model Card: embedder — SFace 2021dec

- Component: embedder
- Model name and version: SFace, OpenCV Zoo `face_recognition_sface_2021dec.onnx`
- `model_version` in observations: `sface-2021dec@0ba9fbfa`
- Status: baseline selected (D-14); MobileFaceNet/ArcFace fine-tune not started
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
| Verification FNMR @ FMR=1e-3 (quality-passing test pairs, ROC) | **13.76%** (95% CI 11.30–16.38%) — misses <= 5% gate | CelebA aligned subset (2,000 identities), 5,983 genuine / 5,980 impostor test pairs | Ryzen 7 8840HS, CPU | `eval/results/celeba-subset2000-v1/` |
| Verification FNMR @ FMR=1e-2 / 1e-4 | 9.29% / 18.02% | same | same | same |
| Frozen validation threshold operating point | threshold 0.371719, margin 0.1; test FMR 0.134% (95% CI 0.050–0.234%), test FNMR 13.00% (10.45–15.62%) | validation 5,987/5,986 pairs; test 5,983/5,980 pairs | same | same |
| Open-set Rank-1 / Rank-5 | 91.65% / 94.80% (4,985 known probes, 271 gallery identities) | CelebA aligned subset test split | same | same |
| Open-set unknown-probe FAR at frozen threshold | **26.96%** (172/638 unknown probes) — safety warning | same | same | same |
| Open-set DIR@FAR=1e-3 | 79.18% | same | same | same |
| 1:N decision outcomes (all 6,296 non-gallery test images) | match 66.03%, no_match 21.36%, uncertain 12.45%, insufficient_quality 0.16%; match precision 99.09% | same | same | same |
| Detect-to-decision latency p95 | 24.05 ms (p50 21.19 ms, 200 test images, 2 ORT threads, single process) | evaluation test sample | same | same |
| Peak process RAM / model footprint | 283.91 MB / 38.929 MB | single-process probe / FP32 ONNX files | same | same |

### Limitations and known failure modes
- **Primary gate missed:** FNMR at FMR=1e-3 is 13.76% on the CelebA aligned subset (target <= 5%). The baseline is not selected for deployment; fine-tuning MobileFaceNet + ArcFace is blocked on owner approval and GPU access (script and notebook are ready).
- Accuracy on the full 10,177-identity CelebA set, unaligned in-the-wild originals, CCTV, drone or hostel imagery is not measured. Do not infer performance across domains.
- Pretraining leakage risk: SFace was pretrained on a large celebrity-web dataset that may overlap CelebA; identity-disjoint splits protect only our calibration/evaluation, so these numbers may be optimistic.
- Open-set unknown-probe FAR at the verification threshold is 26.96% before the margin rule. The all-image 1:N policy produced 66.03% matches with 99.09% precision and 12.45% uncertain outcomes, but unknown-probe handling still needs review before any candidate-search use.
- Fairness is indicative only: 15 attribute groups exceeded 1.5x the overall FNMR or FMR on coarse CelebA labels; no demographic fairness claim is made.
- Robustness is synthetic only: 7 of 8 degradation slices were flagged weak (e.g. gaussian blur FNMR 28.45%, occlusion 29.08%, motion blur FNMR 19.47% and FMR 1.65%); no real camera/CCTV/drone condition was measured.
- LFW sanity benchmark was skipped (official site unreachable; terms unclear). INT8 quantization and 30-minute soak are not run.
- Embeddings from different `model_version`s must never be compared; gallery filters by embedder version.

## Placeholder stub models

`StubDetector` and `StubEmbedder` (`model_version = "stub-0.0.0"`, `provenance.is_stub = true`) exist only for tests and the stub demo. Placeholder outputs carry no accuracy, speed or fitness claim. Reports using them are labelled **"not evidence"**.
