# Final Report — Idem v0.1.0 (Prototype)

Date: 2026-12-20. Status: S1–S6 implementation is complete and verified locally, and Stage-1 evaluation ran on a 2,000-identity CelebA aligned subset (39,632 images). The baseline **misses the primary verification gate** (FNMR@FMR=1e-3 = 13.76% vs <= 5%) and passes open-set rank-1 (91.65%), latency p95 (24.05 ms), RAM, footprint and throughput targets. The full 10,177-identity run, unaligned originals, LFW sanity benchmark and consented-set evaluation were not run. Fine-tune is scripted but **blocked on owner approval and GPU access**. No deployed model exists.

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
| `evaluation` | Seeded identity-disjoint splits, pairs, FMR/FNMR/ROC/DET/rank-k/DIR@FAR with bootstrap CI, calibration, degradations, synthetic anomaly scenarios, run bundles, face evaluation runner, sanity checks, SVG plots/REPORT.md writer |
| `telemetry` | Stage timers, percentiles, RSS |
| Dashboard | Streamlit review/audit view |

Tooling added for the evaluation instructions: `scripts/run_face_eval.py` (full Stage-1 run), `scripts/ingest_consented.py` and `scripts/delete_consented.py` (consented-set encryption/deletion), `docs/CONSENT_TEMPLATE.md`, and a resumable fine-tune script/notebook (`scripts/finetune_mobilefacenet.py`, `notebooks/idem_finetune_colab.ipynb`; blocked, not run).

Docs: `docs/PROGRESS.md`, `docs/decisions.md`, `docs/MODEL_CARD.md`, `docs/API.md`, `docs/SECURITY.md`, `docs/PRIVACY_AND_RETENTION.md`, `docs/DATASET_TERMS.md`, `docs/RUN_ON_CLOUD.md`, plus updated planning docs 00–14. Hostel path C is design-only in `docs/12_hostel_biometric_design.md`.

## 2. Models, versions, checksums, licenses

| Component | Model | `model_version` | SHA256 | License |
|---|---|---|---|---|
| Detector | YuNet 2023mar (OpenCV Zoo) | `yunet-2023mar@8f2383e4` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | Apache-2.0 (OpenCV Zoo); YuNet upstream MIT (libfacedetection) |
| Embedder | SFace 2021dec (OpenCV Zoo) | `sface-2021dec@0ba9fbfa` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | Apache-2.0 (OpenCV Zoo / OpenCV) |

Pinned in `models/MODELS.lock`; weights are not committed. `python scripts/fetch_models.py --check` verified both hashes.

## 3. Metrics vs gates

Stage-1 development run `subset2000-v1`: CelebA aligned images (`img_align_celeba`), subset of 2,000/10,177 identities (seed 99; not the full benchmark), 39,632 images; identity-disjoint splits 1,379/282/339 train/val/test; test 6,567 images. Report: `eval/results/celeba-subset2000-v1/REPORT.md`. Environment: Linux x86_64, AMD Ryzen 7 8840HS (16 logical cores), 30.63 GB RAM, Python 3.12.3, ONNX Runtime 1.32.0.

| Gate | Target | Measured | Status |
|---|---|---|---|
| Verification FNMR @ FMR=1e-3 (quality-passing held-out test pairs, ROC) | <= 5% (also report 1e-2, 1e-4) | **13.76%** [11.30%, 16.38%]; FNMR@1e-2 9.29%, @1e-4 18.02%; all-pairs view 13.50% | **FAIL** |
| Frozen validation threshold operating point | FMR near 1e-3; report both | Threshold 0.371719, margin 0.1; test FMR 0.134% [0.050%, 0.234%], test FNMR 13.00% [10.448%, 15.619%] (quality-passing pairs: 5,983 genuine / 5,980 impostor) | REPORTED |
| Open-set rank-1 | >= 90% on quality-passing probes | 91.65% (4,985 known probes, 271 gallery identities); rank-5 94.80%; DIR@FAR=1e-3 79.18%; **unknown-probe FAR at frozen threshold 26.96% (172/638)** | **PASS** (unknown FAR warning) |
| Latency p95, CPU | <= 80 ms/face detect-to-decision | 24.052 ms p95 (p50 21.185 ms; 200 faces, single process, 2 ORT threads) | PASS |
| Matching at 10k gallery | <= 5 ms | p50 0.018 ms, p95 0.02 ms (`eval/results/bench/bench.json`) | PASS |
| Throughput 6 sources @ 4 fps | CPU < 70%, RAM < 800 MB | Single-process capacity estimate 46.10 faces/s vs 24 required (clean extraction 45.97 images/s with 10 workers; excludes tracking/DB/network); probe peak RSS 283.91 MB; sustained live-stream CPU not measured | PASS (estimate; sustained not measured) |
| Model footprint FP32 | <= 40 MB | 38.929 MB (0.233 + 38.696) | PASS |
| Detection and quality stats | Report failures and rejection | Detection failures 19/39,632 (0.048%; test 4/6,567 = 0.061%); quality rejection 0.16% overall, 0.152% test; test quality-passing 99.85% | REPORTED |
| INT8 footprint/accuracy | <= 15 MB; FNMR drop <= 1% abs | Not produced (needs a gate pass and separate quantisation run) | NOT STARTED |
| Robustness slices | Per-slice report, none omitted | 8 synthetic slices measured; 7 flagged weak (gaussian_blur 28.45% FNMR, occlusion 29.08%, motion_blur 19.47% FNMR + 1.65% FMR, downscale_0.5 15.22%, brightness_contrast 14.80%, rotate_10 13.33%, perspective 12.60%); jpeg_q25 15.97% not flagged | REPORTED / weak |
| Fairness slices | Per-attribute report; >1.5x overall flagged | 40 attributes; 15 flagged groups (coarse labels; e.g. Blurry FNMR 20.54%, Arched_Eyebrows FMR 0.277%) | REPORTED (indicative only) |
| Sanity checks (Section 5) | All applicable checks pass | 7 passed, 0 failed, 1 skipped (LFW: official site unreachable, terms unclear) | PASS (1 skipped) |
| Stability 30-min soak | No crash; RSS growth <= 10% | Not run; 6-source synthetic stub run functional | NOT MEASURED |
| Anomaly layer | Recall >= 90%; benign false-alert <= 5% | Synthetic scenario: recall 1.0 (5/5), false-alert rate 0.0 (0/5) | PASS (synthetic scenario) |
| Calibration | Fit on validation only; test touched once | Thresholds fit on 5,987 genuine / 5,986 impostor val pairs; test opened once; frozen threshold 0.371719; margin 0.1 | PASS (procedure) |
| Security | Encrypted templates, audit chain verifies, no raw frames, tests pass | 147 pytest tests pass; tamper tests pass; no raw frames by default | PASS |

Decision-level stats (all 6,296 non-gallery test images through the 1:N policy): match 66.03% (precision 99.09%, 4,119/4,157 correct), no_match 21.36%, uncertain 12.45%, insufficient_quality 0.16%. Error analysis: 8 false matches, 778 false non-matches (775 with no quality flag, 3 low quality). Sanity parity vs OpenCV: cosine 0.9999991; embedding determinism max diff 0.0; shuffled-label FNMR 0.996 / FMR 0.0035.

### Robustness and fairness slices
Synthetic degradations and 40 coarse CelebA attribute slices were run on the test split (Section 3 table). Seven of eight degradations and 15 attribute groups were flagged weak. These are development-benchmark signals only; no real camera/CCTV/drone robustness or demographic fairness claim is made.

### Caveats (evaluation instructions Section 3)
- **Pretraining leakage:** SFace was pretrained on a large celebrity-web dataset that may overlap CelebA. Identity-disjoint splits protect only our calibration/test splits, not the pretrained model's prior exposure. Treat all CelebA numbers as a development benchmark, possibly optimistic.
- **Domain gap:** celebrity aligned stills are not CCTV, hostel entrances, indoor rooms or drone footage. Do not claim transfer from these numbers.
- **Annotation limits:** CelebA attribute labels are coarse; fairness slices are indicative only.
- **Aligned subset:** `img_align_celeba` (178×218 aligned stills) was used, not the unaligned originals (disk limit), so detection is easier than in full scenes.
- **LFW skipped:** official site unreachable and terms unclear; no LFW number is reported.
- **No perfection claim:** these are prototype results with failures and unknowns; do not claim perfect, robust or real-time-at-scale performance.

### Synthetic harness and scenario evidence
- `eval/results/scenarios/`: 5 injected anomalies expected and detected, 0 false alerts on benign events.
- `eval/results/synthetic-harness/`: random synthetic embeddings exercise splits, calibration, CI and open-set metrics; explicitly labelled **not evidence** and not a face model result.

## 4. Latency and resource tables

| Measurement | p50 | p95 | Conditions |
|---|---|---|---|
| YuNet detect | 9.936 ms | 13.439 ms | 320×240 synthetic image, 640×640 model input, 20 runs after warm-up |
| SFace embed | 11.866 ms | 15.443 ms | 112×112 synthetic crop, 20 runs |
| Detect-to-decision stages (benchmark) | — | 28.882 ms | detect + embed; excludes I/O, tracking, DB |
| Detect-to-decision (Stage-1 probe) | 21.185 ms | 24.052 ms | 200 test faces, detect + quality + align + embed, single process, 2 ORT threads; excludes I/O, tracking, DB |
| Matching, 1k templates | 0.007 ms | 0.008 ms | 128-d float32 matmul, 200 runs |
| Matching, 10k templates | 0.018 ms | 0.02 ms | same |
| RSS (benchmark / Stage-1 probe) | — | 278.75 MB / 283.91 MB | process peak |
| Model files | 0.233 MB + 38.696 MB | — | FP32 ONNX |

## 5. Anomaly results
Synthetic multi-source scenario (`scripts/run_scenarios.py`): injected AN-01 (cross-source conflict, 4 s apart), AN-02 (implausible transition, 20 s vs 60 s minimum), AN-03 (5 uncertain outcomes in window), AN-04 (8 s clock skew), AN-05 (duplicate observation ID) — all 5 detected; benign normal sightings, insufficient and low-quality events produced 0 false alerts. Every anomaly event is `review_status = pending` and `is_anomaly_proof = false`.

## 6. Security and privacy summary
- Fernet-encrypted templates at rest (`IDEM_TEMPLATE_KEY` from env, never in repo); tests prove ciphertext on disk and deletion completeness.
- SHA256 hash-chained append-only audit log; tamper detection tests pass; reviews and admin actions are logged.
- Role tokens from env for source/reviewer/admin; consent gate enforced for enrollment.
- Raw frames and face crops are not persisted by default; logs contain IDs/scores only.
- Retention purge implemented with configurable days; recent-observation store is TTL in memory.
- Consented-set tooling encrypts images with a separate key (`IDEM_CONSENT_KEY`) and records deletions without image bytes.
- Details: `docs/SECURITY.md`, `docs/PRIVACY_AND_RETENTION.md`, `docs/03_threat_model.md`.

## 7. Known limitations and open risks
1. **Primary verification gate missed.** FNMR at FMR=1e-3 is 13.76% on the CelebA aligned subset (target <= 5%). The baseline is not selected for deployment; fine-tune is blocked on owner approval and GPU access.
2. **Development subset only.** Only 2,000/10,177 identities and aligned stills were evaluated, not the full dataset or unaligned originals. Pretraining overlap may make numbers optimistic; domain transfer to CCTV, hostel or drone data is unproven.
3. **Open-set risk.** Unknown-probe FAR at the verification threshold is 26.96%; the margin policy leaves 12.45% uncertain decisions on non-gallery test images. Review before any candidate-search use.
4. **LFW sanity skipped** due to unreachable official site and unclear terms (D-27); no LFW number is reported.
5. **Quality gate is heuristic and uncalibrated** (A-10); it rejected 0.15% of test images and missed most false non-matches (775 had no quality flag).
6. **Robustness and fairness are weak/indicative:** 7/8 synthetic degradation slices and 15 coarse attribute groups flagged; no real condition or demographic claim.
7. **No 30-minute soak test, no INT8 quantization, no live-stream CPU measurement.** Throughput is a single-process estimate.
8. **No liveness/anti-spoof**; hostel path is design-only and not implemented.
9. **Source payload signing, key management and TLS deployment are not implemented**; tokens are env-based and suitable for local prototype use only.
10. **Cross-source linking threshold `t_link` is null** until calibration; linking is off by default.
11. **Drone adapter** works on recorded files only; no live flight features and none will be added.
12. **Dependency vulnerability scan** should be rerun in CI (`pip-audit`); pinned versions are current as of this date.

## 8. How to run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e . --no-deps
python scripts/fetch_models.py

make test          # 147 tests
make lint          # ruff
make typecheck     # mypy --strict
make demo          # stub demo (labelled not evidence)
make demo-multi    # 6 simulated sources, stub backend
make bench         # CPU benchmark (requires fetched ONNX models)
make api           # FastAPI server (set IDEM_*_TOKEN and IDEM_TEMPLATE_KEY)
make dashboard     # Streamlit dashboard

# Stage-1 evaluation (requires licensed data under gitignored data/):
python scripts/run_face_eval.py \
  --images-dir data/celeba/img_align_celeba/img_align_celeba \
  --attributes data/celeba/list_attr_celeba.csv \
  --dataset celeba --run-id subset2000-v1 \
  --out eval/results/celeba-subset2000-v1 \
  --work-dir data/eval/celeba-subset2000-v1 \
  --seed 0 --target-fmr 0.001 --workers 14 --ort-threads 1 --bench-sample 200

# Reuse saved faces / robustness slices (about 45 s):
python scripts/run_face_eval.py \
  --images-dir data/celeba/img_align_celeba/img_align_celeba \
  --faces-npz data/eval/celeba-subset2000-v1/faces.npz \
  --attributes data/celeba/list_attr_celeba.csv \
  --dataset celeba --run-id subset2000-v1 \
  --out eval/results/celeba-subset2000-v1 \
  --work-dir data/eval/celeba-subset2000-v1 \
  --seed 0 --target-fmr 0.001 --workers 14 --ort-threads 1 \
  --bench-sample 200 --resume-robustness

# Consented set (see docs/CONSENT_TEMPLATE.md; export IDEM_CONSENT_KEY first):
python scripts/ingest_consented.py \
  --manifest data/consented_raw/manifest.csv \
  --consents data/consented_raw/consents.csv \
  --images-root data/consented_raw/images \
  --out-dir data/consented --lists-out eval/splits/consented.splits.json
python scripts/delete_consented.py --out-dir data/consented --person-id P001

# Demo with frozen calibration on approved clips:
python -m idem.pipeline.cli demo --source <clip.mp4> --backend onnx \
  --gallery <gallery_dir> --consent \
  --calibration eval/results/celeba-subset2000-v1/calibration.json
```

Fine-tune on a cloud GPU (blocked until owner approval): `notebooks/idem_finetune_colab.ipynb` or `scripts/finetune_mobilefacenet.py --help`; see `docs/RUN_ON_CLOUD.md`.

## 9. Compute used
GPU hours: **0**. Local Stage-1 evaluation ran on CPU on 2026-12-19/20: 39,632 images processed at 45.97 images/s (862 s extraction with 10 workers), 8 synthetic robustness slices, 40-attribute fairness, latency/RAM probe and final report/plots in about 45 s from saved faces. A clean-clone verification run also ran on a free Colab CPU runtime (2 vCPU, Intel Xeon @ 2.20 GHz, 12.67 GB RAM, Python 3.13.18) on 2026-12-19: lint, format, mypy, docs check, 122 tests at that time (now 147), both demos, synthetic scenario (5/5 recall) and synthetic harness passed. On that 2-vCPU runtime the measured detect-to-decision p95 was 89.33 ms and estimated capacity was 11.19 faces/s, so the 80 ms latency and 24 faces/s throughput targets are **not met on 2 vCPU**; matching @ 10k p95 was 0.637 ms (PASS) and RSS 231.86 MB (PASS). No GPU training job was run; it stays blocked on owner approval. Details: `docs/RUN_ON_CLOUD.md`; output: `eval/results/colab/bench.json`.

## 10. Next steps
1. Review `eval/results/celeba-subset2000-v1/REPORT.md` and `docs/MODEL_CARD.md`; do not deploy the failing baseline.
2. Owner decides the next remedy: approve the GPU fine-tune (run `notebooks/idem_finetune_colab.ipynb` on Colab/Kaggle T4) and/or request detector/SCRFD and per-profile calibration attempts. Log each attempt in `docs/PROGRESS.md`.
3. Decide on LFW (terms unclear, D-27) and on obtaining unaligned originals / freeing disk for the full 10,177-identity split.
4. Review calibration (threshold 0.371719, margin 0.1), name an approver for D-05 targets, and review open-set unknown-probe FAR 26.96% before any candidate-search use.
5. Stage-2 condition testing and fairness slices with consented data after legal/privacy review, using the consent template and deletion script.
6. After a gate pass: INT8 quantization (FNMR delta <= 1 pt, size <= 15 MB), 30-minute soak test, live-stream CPU measurement, and `pip-audit`.
