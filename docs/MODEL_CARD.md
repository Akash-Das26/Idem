# Model Cards

Two baseline components are pinned in `models/MODELS.lock`. No accuracy metric has been measured on real face data yet (blocked on dataset approval). Benchmark timings below are measured on the stated machine; they are not accuracy claims.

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
| Detection accuracy | Not measured | — | — | — |

### Limitations and known failure modes
- Trained for faces roughly 10×10 to 300×300 px; small or heavily blurred faces may be missed.
- Fixed 640×640 input stretches non-square frames; boxes are mapped back.
- No accuracy, demographic or cross-condition measurements yet.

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
| FMR/FNMR on face data | Not measured | — | — | — |

### Limitations and known failure modes
- Accuracy on CelebA, CCTV, drone or hostel imagery is unmeasured. Do not infer performance across domains.
- Embeddings from different `model_version`s must never be compared; gallery filters by embedder version.
- Demographic performance unmeasured. Fairness slices are required before any real deployment.

## Placeholder stub models

`StubDetector` and `StubEmbedder` (`model_version = "stub-0.0.0"`, `provenance.is_stub = true`) exist only for tests and the stub demo. Placeholder outputs carry no accuracy, speed or fitness claim. Reports using them are labelled **"not evidence"**.
