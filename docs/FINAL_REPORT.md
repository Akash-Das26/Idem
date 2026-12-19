# Final Report — Idem v0.1.0 (Prototype)

Date: 2026-12-18. Status: S1–S6 implementation complete and verified locally; Stage-1 real-face evaluation is blocked on dataset license/approval. No real personal data was downloaded or processed.

> **This is a validated prototype on development data only. It is not approved for operational surveillance or access control. Real deployment requires lawful authority, privacy review, consent where applicable, representative testing, and human oversight.**

## 1. What was built

A modular, CPU-first multi-view face re-identification engine under `src/idem/`:

| Module | Delivered |
|---|---|
| `common` | Config loader (`configs/default.yaml`), explicit errors, timezone-aware Observation model (schema 0.1.1), pure 1:N decision policy (rules R-1..R-8, TC-01..TC-21), structured JSON logging |
| `ingestion` | Image-folder, video-file, recorded-drone and synthetic adapters; frame hash dedupe; clock offsets; adaptive sampling |
| `detection_quality` | YuNet ONNX detector on ONNX Runtime; heuristic quality gate (size, blur, pose, occlusion, detector confidence) with camera and drone profiles; stub detector |
| `alignment` | 5-point similarity transform to 112×112 |
| `embedding` | SFace ONNX embedder (128-d L2-normalized); stub embedder |
| `gallery` | Consent-gated in-memory gallery (model-version isolation) and recent-observation TTL store |
| `matching` | Cosine similarity, top-k ranking |
| `decision` | Calibrated policy loader and uncalibrated wrapper (`uncertain` / `uncalibrated`) |
| `anomaly` | Rules AN-01..AN-05 with exclusion gate, explanations, review status; source health monitor |
| `pipeline` | Multi-source orchestration, per-source IoU tracking, quality-weighted aggregation, non-transitive cross-source linking, CLI |
| `storage` | SQLite WAL store, Fernet-encrypted templates, SHA256 hash-chained audit log, reviews, retention purge |
| `api` | FastAPI with source/reviewer/admin tokens and audit logging |
| `evaluation` | Seeded identity-disjoint splits, pairs, FMR/FNMR/ROC/DET/rank-k/DIR@FAR with bootstrap CI, calibration, degradations, synthetic anomaly scenarios, run bundles |
| `telemetry` | Stage timers, percentiles, RSS |
| Dashboard | Streamlit review/audit view |

Docs: `docs/PROGRESS.md`, `docs/decisions.md`, `docs/MODEL_CARD.md`, `docs/API.md`, `docs/SECURITY.md`, `docs/PRIVACY_AND_RETENTION.md`, `docs/DATASET_TERMS.md`, `docs/RUN_ON_CLOUD.md`, plus updated planning docs 00–14. Hostel path C is design-only in `docs/12_hostel_biometric_design.md`.

## 2. Models, versions, checksums, licenses

| Component | Model | `model_version` | SHA256 | License |
|---|---|---|---|---|
| Detector | YuNet 2023mar (OpenCV Zoo) | `yunet-2023mar@8f2383e4` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | Apache-2.0 (OpenCV Zoo); YuNet upstream MIT (libfacedetection) |
| Embedder | SFace 2021dec (OpenCV Zoo) | `sface-2021dec@0ba9fbfa` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | Apache-2.0 (OpenCV Zoo / OpenCV) |

Pinned in `models/MODELS.lock`; weights are not committed. `python scripts/fetch_models.py --check` verified both hashes.

## 3. Metrics vs gates

Measured on: Linux x86_64, AMD Ryzen 7 8840HS (16 logical cores), 30.63 GB RAM, Python 3.12.3, ONNX Runtime 1.32.0, 2 intra-op threads. Benchmark: `eval/results/bench/bench.json`.

| Gate | Target | Measured | Status |
|---|---|---|---|
| Verification FNMR @ FMR=1e-3 (held-out face pairs) | <= 5% (also report 1e-4) | Not measured on real face data. Synthetic harness: 0.0 (not evidence) | BLOCKED (dataset approval) |
| Open-set rank-1 | >= 90% on quality-passing probes | Not measured on real face data. Synthetic harness: 1.0 (not evidence) | BLOCKED (dataset approval) |
| Latency p95, CPU | <= 80 ms/face detect-to-decision | 28.88 ms (YuNet 13.44 ms + SFace 15.44 ms, one face, synthetic 320×240 input) | PASS (stage latency) |
| Matching at 10k gallery | <= 5 ms | p50 0.018 ms, p95 0.02 ms (pre-normalized templates) | PASS |
| Throughput 6 sources @ 4 fps | CPU < 70%, RAM < 800 MB | Estimated capacity 34.6 faces/s vs 24 required (excludes tracking/IO); RSS 278.75 MB; sustained live-stream CPU not measured | PARTIAL |
| Model footprint FP32 | <= 40 MB | 38.93 MB (0.233 + 38.696) | PASS |
| INT8 footprint/accuracy | <= 15 MB; FNMR drop <= 1% abs | Not produced (needs validation data) | NOT STARTED |
| Robustness slices | Per-slice report, none omitted | Synthetic degradation tools exist; no face-data slices | NOT MEASURED |
| Stability 30-min soak | No crash; RSS growth <= 10% | Not run; 6-source synthetic stub run functional | NOT MEASURED |
| Anomaly layer | Recall >= 90%; benign false-alert <= 5% | Synthetic scenario: recall 1.0 (5/5), false-alert rate 0.0 (0/5) | PASS (synthetic scenario) |
| Calibration | Fit on validation only; test touched once | Harness follows procedure; real calibration pending face data | PARTIAL / BLOCKED |
| Security | Encrypted templates, audit chain verifies, no raw frames, tests pass | 122 pytest tests pass; tamper tests pass; no raw frames by default | PASS |

### Robustness and fairness slices
Not measured. Degradation functions (blur, motion blur, brightness/contrast, downscale, occlusion, JPEG, rotation) and slice metric hooks are implemented in `src/idem/evaluation/degradations.py` and `src/idem/evaluation/metrics.py`. No demographic or attribute fairness slice has been computed; none may be claimed.

### Synthetic harness and scenario evidence
- `eval/results/scenarios/`: 5 injected anomalies expected and detected, 0 false alerts on benign events.
- `eval/results/synthetic-harness/`: random synthetic embeddings exercise splits, calibration, CI and open-set metrics; explicitly labelled **not evidence** and not a face model result.

## 4. Latency and resource tables

| Measurement | p50 | p95 | Conditions |
|---|---|---|---|
| YuNet detect | 9.936 ms | 13.439 ms | 320×240 synthetic image, 640×640 model input, 20 runs after warm-up |
| SFace embed | 11.866 ms | 15.443 ms | 112×112 synthetic crop, 20 runs |
| Detect-to-decision stages | — | 28.882 ms | detect + embed; excludes I/O, tracking, DB |
| Matching, 1k templates | 0.007 ms | 0.008 ms | 128-d float32 matmul, 200 runs |
| Matching, 10k templates | 0.018 ms | 0.02 ms | same |
| RSS | — | 278.75 MB | process peak after benchmark |
| Model files | 0.233 MB + 38.696 MB | — | FP32 ONNX |

## 5. Anomaly results
Synthetic multi-source scenario (`scripts/run_scenarios.py`): injected AN-01 (cross-source conflict, 4 s apart), AN-02 (implausible transition, 20 s vs 60 s minimum), AN-03 (5 uncertain outcomes in window), AN-04 (8 s clock skew), AN-05 (duplicate observation ID) — all 5 detected; benign normal sightings, insufficient and low-quality events produced 0 false alerts. Every anomaly event is `review_status = pending` and `is_anomaly_proof = false`.

## 6. Security and privacy summary
- Fernet-encrypted templates at rest (`IDEM_TEMPLATE_KEY` from env, never in repo); tests prove ciphertext on disk and deletion completeness.
- SHA256 hash-chained append-only audit log; tamper detection tests pass; reviews and admin actions are logged.
- Role tokens from env for source/reviewer/admin; consent gate enforced for enrollment.
- Raw frames and face crops are not persisted by default; logs contain IDs/scores only.
- Retention purge implemented with configurable days; recent-observation store is TTL in memory.
- Details: `docs/SECURITY.md`, `docs/PRIVACY_AND_RETENTION.md`, `docs/03_threat_model.md`.

## 7. Known limitations and open risks
1. **No real-face accuracy measurement.** FMR/FNMR, rank-1, robustness, fairness and calibration gates are open. Stage-1 evaluation is blocked on the CelebA license screen and approved data access (`docs/DATASET_TERMS.md`).
2. **Detection/embedding were smoke-tested only on synthetic drawings** (0 faces detected, as expected). Real face decode/alignment parity with OpenCV was implemented from the OpenCV reference code but not yet compared on face images.
3. **Quality gate is heuristic and uncalibrated** (A-10); thresholds and blur floors need validation data.
4. **No 30-minute soak test, no INT8 quantization, no live-stream CPU measurement.**
5. **No liveness/anti-spoof**; hostel path is design-only and not implemented.
6. **Source payload signing, key management and TLS deployment are not implemented**; tokens are env-based and suitable for local prototype use only.
7. **Cross-source linking threshold `t_link` is null** until calibration; linking is off by default.
8. **Drone adapter** works on recorded files only; no live flight features and none will be added.
9. **Dependency vulnerability scan** should be rerun in CI (`pip-audit`); pinned versions are current as of this date.

## 8. How to run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e . --no-deps
python scripts/fetch_models.py

make test          # 122 tests
make lint          # ruff
make typecheck     # mypy --strict
make demo          # stub demo (labelled not evidence)
make demo-multi    # 6 simulated sources, stub backend
make bench         # CPU benchmark (requires fetched ONNX models)
make api           # FastAPI server (set IDEM_*_TOKEN and IDEM_TEMPLATE_KEY)
make dashboard     # Streamlit dashboard

# With approved face data once available:
python scripts/run_eval.py --npz <embeddings.npz> --out eval/results/celeba \
  --model-version sface-2021dec@0ba9fbfa --dataset celeba
python -m idem.pipeline.cli demo --source <clip.mp4> --backend onnx \
  --gallery <gallery_dir> --consent --calibration eval/results/celeba/calibration.json
```

## 9. Compute used
GPU hours: **0**. Local work ran on CPU. A clean-clone verification run also ran on a free Colab CPU runtime (2 vCPU, Intel Xeon @ 2.20 GHz, 12.67 GB RAM, Python 3.13.18) on 2026-12-19: lint, format, mypy, docs check, 122 tests, both demos, synthetic scenario (5/5 recall) and synthetic harness passed. On that 2-vCPU runtime the measured detect-to-decision p95 was 89.33 ms and estimated capacity was 11.19 faces/s, so the 80 ms latency and 24 faces/s throughput targets are **not met on 2 vCPU**; matching @ 10k p95 was 0.637 ms (PASS) and RSS 231.86 MB (PASS). No GPU training job was run; it stays blocked on dataset approval. Details: `docs/RUN_ON_CLOUD.md`; output: `eval/results/colab/bench.json`.

## 10. Next steps
1. Owner completes `docs/DATASET_TERMS.md` license screen and approves data access.
2. Produce approved embeddings/validation clips and run `scripts/run_eval.py`; verify detection/embedding against OpenCV on real images.
3. Review calibration, name approver for D-05 targets, then run demo with `--calibration`.
4. Add 30-minute soak test and INT8 quantization experiment on real validation embeddings.
5. Stage-2 condition testing and fairness slices with consented data after legal/privacy review.
