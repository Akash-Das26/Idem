<div align="center">

<img src="docs/assets/readme/hero.png" alt="Idem — abstract multi-view biometric mesh" width="100%" />

# IDEM

### MULTI-VIEW FACE RE-IDENTIFICATION // CPU-FIRST // AUDIT-READY

**Six cameras. One identity graph. Zero forced guesses.**

[![CI](https://img.shields.io/github/actions/workflow/status/Akash-Das26/Idem/ci.yml?branch=main&style=flat-square&label=ci&labelColor=070b17)](https://github.com/Akash-Das26/Idem/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11--3.13-22d3ee?style=flat-square&labelColor=070b17)
![Tests](https://img.shields.io/badge/tests-130%20passing-34d399?style=flat-square&labelColor=070b17)
![License](https://img.shields.io/badge/license-Idem%20Group%20License-f472b6?style=flat-square&labelColor=070b17)
![Status](https://img.shields.io/badge/status-prototype%20%C2%B7%20FNMR%20gate%20miss-f87171?style=flat-square&labelColor=070b17)

</div>

> **Prototype status (2026-12-20).** S1–S6 implementation is complete and verified on local CPU. Stage-1 evaluation ran on a **2,000-identity subset of CelebA aligned images** (39,632 images; not the full benchmark). The baseline **misses the primary verification gate**: FNMR@FMR=1e-3 = **13.76%** (target ≤ 5%); open-set rank-1 is **91.65%** (target ≥ 90%); latency p95 is **24.05 ms**. LFW sanity was skipped (terms unclear), the full 10,177-identity set and unaligned originals were not run, and GPU fine-tuning is **blocked on owner approval**. No deployed model exists. Details: [eval/results/celeba-subset2000-v1/REPORT.md](eval/results/celeba-subset2000-v1/REPORT.md).

**Source of truth:** [face_reidentification_vision_blueprint.pdf](face_reidentification_vision_blueprint.pdf) · **Progress:** [docs/PROGRESS.md](docs/PROGRESS.md) · **Full report:** [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md)

---

## ◈ // WHAT IS IDEM

Idem is a modular, CPU-first face re-identification engine. It takes face observations from multiple cameras, recorded drones, image folders or synthetic test feeds, compares them across sources, and returns one of four honest outcomes with full provenance.

| Outcome | When it fires | What it means |
|---|---|---|
| **MATCH** | Score passes a calibrated threshold **and** a margin over the second-best identity | A calibrated 1:N identification with a clear winner |
| **NO MATCH** | Best score sits below the calibrated threshold | No enrolled identity fits in the gallery |
| **UNCERTAIN** | Thresholds are uncalibrated, or the top-two margin is too thin | The system refuses to guess |
| **INSUFFICIENT QUALITY** | Size, blur, pose, occlusion or confidence fails the quality gate | The face is rejected before matching |

A separate anomaly layer watches sequences across sources, flags conflicts for **human review**, and never marks anyone as guilty. The consent-based hostel access path is **design only** in this phase ([docs/12_hostel_biometric_design.md](docs/12_hostel_biometric_design.md)).

### Core design rules

- **No forced binary.** `uncertain` and `insufficient_quality` are valid outputs.
- **Provenance or it didn't happen.** Every observation keeps `source_id`, `observation_id`, `timestamp`, `quality`, `model_version` and `provenance`.
- **Similarity is not probability.** Scores become decisions only after validation-only calibration.
- **Review, not enforcement.** Anomaly signals route to a person. They are never proof of wrongdoing.
- **Privacy by default.** Templates are encrypted at rest. Raw frames are not stored by default. No face data, model weights or secrets are committed.
- **No unmeasured claims.** Stub outputs are marked `not evidence`. Blocked gates are reported as blocked.

---

## ◈ // SYSTEM MAP

<div align="center">
<img src="docs/assets/readme/architecture.png" alt="Idem pipeline architecture" width="100%" />
</div>

| Stage | Module | Job |
|---|---|---|
| Ingestion & tracking | `src/idem/ingestion/`, `src/idem/pipeline/` | File, folder, video, recorded-drone and synthetic adapters; frame-hash dedupe; clock offsets; adaptive sampling; per-source IoU tracking |
| Detection & quality | `src/idem/detection_quality/` | YuNet ONNX detector; heuristic quality gate for size, blur, pose, occlusion and confidence; camera and drone profiles |
| Alignment | `src/idem/alignment/` | 5-point similarity warp to a canonical 112×112 crop |
| Embedding | `src/idem/embedding/` | SFace ONNX embedder; 128-d L2-normalized vector; model-version isolation |
| Matching & decision | `src/idem/matching/`, `src/idem/common/decision.py` | Cosine similarity, top-k ranking, calibrated threshold + margin policy, uncalibrated fallback |
| Anomaly layer | `src/idem/anomaly/` | Rules AN-01..AN-05, exclusion gate, explanations, source-health monitor |
| Storage & audit | `src/idem/storage/` | SQLite WAL store, Fernet-encrypted templates, SHA256 hash-chained audit log, reviews, retention purge |
| API & dashboard | `src/idem/api/`, `dashboard/` | FastAPI with source, reviewer and admin role tokens; Streamlit review dashboard |
| Evaluation | `src/idem/evaluation/` | Seeded identity-disjoint splits, pairs, FMR/FNMR, ROC/DET, rank-k, DIR@FAR, bootstrap CI, calibration, degradations, scenarios, face runner, sanity checks, SVG plots/REPORT.md writer |

---

## ◈ // SMALL THEORY, FAST

| Concept | One-line theory | In Idem |
|---|---|---|
| **Embedding** | A face crop becomes a 128-d unit vector. The same person lands near the same direction in vector space. | SFace output, L2-normalized, float32 |
| **Cosine similarity** | For two unit vectors, cosine similarity is their dot product. It measures angle, not probability. | One matrix multiply against pre-normalized gallery templates |
| **Threshold + margin** | A match needs the top score above a cutoff **and** a safe gap above the runner-up. | Null thresholds return `uncertain` with reason `uncalibrated`; no silent default |
| **FMR / FNMR** | FMR = share of impostor pairs wrongly accepted. FNMR = share of genuine pairs wrongly rejected. Report both at a fixed operating point. | Calibration targets FMR on validation pairs only; test is held out |
| **Quality gate** | Tiny, blurry, side-turned or occluded faces produce weak embeddings and false confidence. Reject early. | Size ratio, Laplacian blur, landmark pose, occlusion heuristic, detector confidence |
| **Anomaly layer** | One person appearing in two places in an impossible time is an inconsistency signal, not a verdict. | AN-01..AN-05 cross-observation checks → review queue |
| **Encrypted template + hash chain** | Encrypt stored templates so a leaked database is not a face database. Chain audit entries with SHA256 so edits break the chain. | Fernet key from `IDEM_TEMPLATE_KEY`; `verify_audit_chain()` detects tampering |
| **Provenance** | Every output must trace back to its input, model version and policy version. | Observation schema 0.1.1; `model_version`, `calibration_id`, `threshold_version` on records |

---

## ◈ // STAGE-1 DEVELOPMENT EVALUATION (CelebA SUBSET)

> **Development benchmark, possibly optimistic.** Run `subset2000-v1`: 2,000 of 10,177 identities (seed 99), aligned `img_align_celeba` stills, 39,632 images, identity-disjoint splits 1,379 / 282 / 339 train / val / test, test 6,567 images. Raw images and embeddings stay in gitignored `data/`; only metrics, IDs, hashes, plots and report are committed. Report: [eval/results/celeba-subset2000-v1/REPORT.md](eval/results/celeba-subset2000-v1/REPORT.md).

| Verification gate (test, validation-fitted thresholds) | Result | Status |
|---|---|---|
| FNMR @ FMR=1e-3, quality-passing pairs (ROC) | **13.76%** [11.30%, 16.38%] (5,983 genuine / 5,980 impostor pairs) | **FAIL** (target ≤ 5%) |
| FNMR @ FMR=1e-2 / 1e-4, quality-passing pairs | 9.29% / 18.02% | reported |
| Frozen validation threshold 0.371719, margin 0.1 | test FMR 0.134% [0.050%, 0.234%] · test FNMR 13.00% [10.45%, 15.62%] | reported |
| Open-set rank-1 (quality-passing probes) | **91.65%** (4,985 known probes, 271 gallery identities) · rank-5 94.80% | **PASS** (target ≥ 90%) |
| Open-set unknown-probe FAR at frozen threshold | **26.96%** (172/638) — warning | flagged |
| DIR@FAR=1e-3; 1:N decision outcomes (6,296 non-gallery test images) | 79.18%; match 66.03% (precision 99.09%), no_match 21.36%, uncertain 12.45%, insufficient_quality 0.16% | reported |
| Detection failure / quality rejection | 19/39,632 (0.048%; test 0.061%); quality rejection 0.16% overall, 0.152% test | reported |
| Stage-1 latency p95 (200 test faces, 2 ORT threads) | 24.05 ms (p50 21.19 ms) | **PASS** (≤ 80 ms) |

- **Robustness (synthetic degradations):** 8 slices measured; 7 flagged weak — gaussian_blur 28.45% FNMR (8.16% quality rejection), occlusion 29.08%, motion_blur 19.47% FNMR + 1.65% FMR, downscale_0.5 15.22%, brightness_contrast 14.80%, rotate_10 13.33%, perspective 12.60%; jpeg_q25 15.97% not flagged.
- **Fairness (coarse CelebA attributes):** 40 attributes, 15 flagged groups (e.g. Blurry FNMR 20.54%, Arched_Eyebrows FMR 0.277%); indicative only.
- **Sanity checks:** 7 passed, 0 failed, 1 skipped (LFW: official site unreachable, terms unclear). OpenCV preprocessing parity cosine 0.9999991; embedding determinism max diff 0.0; leakage 0; shuffled-label FNMR 0.996 / FMR 0.0035.
- **Caveats:** SFace pretraining may overlap CelebA (numbers may be optimistic); celebrity aligned stills are not CCTV/hostel/drone footage; attribute labels are coarse; aligned subset makes detection easier than full scenes; no perfection claim. The fine-tune remedy script/notebook is ready but **BLOCKED_ON_USER** (owner approval + GPU).

---

## ◈ // MEASURED TELEMETRY

**Benchmark machine:** AMD Ryzen 7 8840HS (16 logical cores), 30.63 GB RAM, Linux x86_64, Python 3.12.3, ONNX Runtime 1.32.0, 2 intra-op threads, 20 timed runs after warm-up. Source: [eval/results/bench/bench.json](eval/results/bench/bench.json).

<div align="center">
<img src="docs/assets/readme/latency.png" alt="Measured latency on CPU" width="100%" />
</div>

### Latency vs gate

| Measurement | p50 | p95 | Gate | Status |
|---|---:|---:|---|---|
| YuNet detect (320×240 input, 640×640 model input) | 9.936 ms | 13.439 ms | — | stage metric |
| SFace embed (112×112 crop) | 11.866 ms | 15.443 ms | — | stage metric |
| Detect → decision (benchmark stage sum) | — | **28.882 ms** | ≤ 80 ms per face | **PASS** on target CPU |
| Detect → decision (Stage-1 probe, 200 faces) | 21.185 ms | **24.052 ms** | ≤ 80 ms per face | **PASS** on target CPU |
| Matching @ 1,000 templates | 0.007 ms | 0.008 ms | — | scale check |
| Matching @ 10,000 templates | 0.018 ms | 0.020 ms | ≤ 5 ms | **PASS** |
| Model footprint (FP32) | 38.93 MB | — | ≤ 40 MB | **PASS** |
| Process RSS (benchmark / Stage-1 probe) | 278.75 / 283.91 MB | — | < 800 MB budget | **PASS** |

<div align="center">
<img src="docs/assets/readme/matching_scale.png" alt="Gallery matching latency at 1k and 10k templates" width="100%" />
</div>

<div align="center">
<img src="docs/assets/readme/throughput.png" alt="Throughput capacity and resource budget" width="100%" />
</div>

| Throughput estimate | Value | Note |
|---|---:|---|
| Demand for 6 sources @ 4 fps | 24.00 faces/s | One face per frame assumption |
| Estimated capacity (benchmark stage sum) | 34.62 faces/s | `1000 / (detect_p95 + embed_p95)`; excludes tracking and I/O |
| Estimated capacity (Stage-1 probe) | 46.10 faces/s | Single-process estimate; clean extraction 45.97 images/s with 10 workers |
| Estimated headroom | +44% (benchmark) / +92% (Stage-1) | Estimates only; sustained live-stream CPU was **not measured** |

**Cloud CPU verification (Colab).** A clean clone was installed and verified on a free Colab CPU runtime (2 vCPU Intel Xeon @ 2.20 GHz, 12.67 GB RAM, Python 3.13.18) on 2026-12-19: lint, format, mypy, docs check, tests (122 at that run; 130 now), both stub demos, the synthetic anomaly scenario (5/5 recall) and the synthetic harness all passed. Efficiency on that 2-vCPU runtime: matching @ 10k p95 **0.637 ms** (PASS) and RSS **231.86 MB** (PASS), but detect → decision p95 **89.33 ms** and estimated capacity **11.19 faces/s** do **not** meet the 80 ms and 24 faces/s targets. Reproduce with [notebooks/idem_colab_eval.ipynb](notebooks/idem_colab_eval.ipynb); recorded output: [eval/results/colab/bench.json](eval/results/colab/bench.json).

**Comparison of model candidates**

| Slot | Selected baseline | Version | Footprint | License | Challenger status |
|---|---|---|---:|---|---|
| Detector | YuNet 2023mar (OpenCV Zoo) | `yunet-2023mar@8f2383e4` | 0.233 MB | Apache-2.0 (upstream MIT) | SCRFD-500M not evaluated |
| Embedder | SFace 2021dec (OpenCV Zoo) | `sface-2021dec@0ba9fbfa` | 38.696 MB | Apache-2.0 | MobileFaceNet / ArcFace fine-tune script + notebook ready; **BLOCKED_ON_USER** (approval + GPU) |

Hashes and source URLs are pinned in [models/MODELS.lock](models/MODELS.lock). Weights are fetched by `scripts/fetch_models.py` and are not committed. Model cards: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

---

## ◈ // GATE SCOREBOARD

<div align="center">
<img src="docs/assets/readme/gates.png" alt="Idem gate scoreboard" width="100%" />
</div>

| Gate | Target | Measured / status detail | Status |
|---|---|---|---|
| Verification FNMR @ FMR=1e-3 | ≤ 5% on held-out quality-passing test pairs | **13.76%** [11.30%, 16.38%] on the CelebA 2,000-identity subset; FNMR@1e-2 9.29%, @1e-4 18.02%; frozen threshold 0.371719 gives test FMR 0.134%, FNMR 13.00% | **FAIL** |
| Open-set rank-1 | ≥ 90% on quality-passing probes | **91.65%** (4,985 known probes); rank-5 94.80%; unknown-probe FAR at frozen threshold **26.96%** (warning) | **PASS** (unknown FAR flagged) |
| Latency p95 (detect → decision) | ≤ 80 ms per face | 24.05 ms Stage-1 probe · 28.88 ms benchmark · 89.33 ms on 2-vCPU Colab | **PASS** on target CPU |
| Matching @ 10k gallery | ≤ 5 ms | p50 0.018 ms · p95 0.020 ms | **PASS** |
| Model footprint (FP32) | ≤ 40 MB | 38.929 MB | **PASS** |
| Throughput 6 sources × 4 fps | 24 faces/s required; sustained CPU < 70%; RAM < 800 MB | 46.10 faces/s Stage-1 estimate · 34.62 benchmark estimate · RSS 283.91 MB probe · sustained live CPU not measured | **PASS estimate / sustained NOT MEASURED** |
| Detection failure / quality rejection | Report both | 0.048% detection failure (19/39,632; test 0.061%) · 0.16% quality rejection overall (0.152% test) | **REPORTED** |
| Robustness slices | Per-slice report, none omitted | 8 synthetic slices; 7 flagged weak (gaussian_blur 28.45%, occlusion 29.08%, motion_blur 19.47%, downscale_0.5 15.22%, brightness_contrast 14.80%, rotate_10 13.33%, perspective 12.60%) | **REPORTED / weak** |
| Fairness slices | Per-attribute report; >1.5x flagged | 40 attributes; 15 flagged groups (coarse labels) | **REPORTED** (indicative) |
| Sanity checks (Section 5) | All applicable pass | 7 pass · 0 fail · 1 skipped (LFW) | **PASS** (1 skipped) |
| Calibration procedure | Fit on validation only; test touched once | Thresholds fit on val pairs only; frozen threshold 0.371719; margin 0.1 | **PASS** |
| Security and privacy | Tamper and role tests pass | 130 tests pass · audit chain verifies | **PASS** |
| Anomaly layer (synthetic) | Recall ≥ 0.90 · false alerts ≤ 0.05 | 1.00 / 0.00 | **PASS** (synthetic) |
| INT8 quantisation | ≤ 15 MB · FNMR drop ≤ 1 pt | Not produced | **NOT STARTED** |
| Stability 30-minute soak | RSS growth ≤ 10% | Not run | **NOT MEASURED** |

Stage-1 numbers cover a 2,000-identity CelebA aligned subset only (`docs/DATASET_TERMS.md` records the non-commercial research terms). The full 10,177-identity run, unaligned originals, LFW sanity benchmark (skipped; terms unclear), consented-set evaluation and GPU fine-tune are open owner decisions. The baseline fails the primary gate and must not be deployed.

---

## ◈ // ANOMALY LAYER

<div align="center">
<img src="docs/assets/readme/anomaly.png" alt="Anomaly scenario results" width="100%" />
</div>

| Rule | Signal | Scenario check |
|---|---|---|
| **AN-01** | Cross-source conflict: same identity at two places at once | 1 injected · detected |
| **AN-02** | Implausible identity transition inside minimum travel time | 1 injected · detected |
| **AN-03** | Repeated low-confidence results from one source | 1 injected · detected |
| **AN-04** | Source inconsistency: clock skew or heartbeat gap | 1 injected · detected |
| **AN-05** | Duplicate or conflicting observation record | 1 injected · detected |

| Scenario metric | Value |
|---|---:|
| Injected anomalies (`synthetic-multi-source-v1`, seed 0) | 5 |
| Predicted anomalies | 5 |
| Matched anomalies | **5 / 5** |
| Recall | **1.00** |
| False alerts on benign events | **0** |
| False-alert rate | **0.00** |

Source: [eval/results/scenarios/metrics.json](eval/results/scenarios/metrics.json) and [eval/results/scenarios/scenario.json](eval/results/scenarios/scenario.json). This synthetic scenario checks rule implementation and review routing, not real-world anomaly prevalence. Anomalies are review signals, never proof of wrongdoing.

---

## ◈ // EVALUATION HARNESS

<div align="center">
<img src="docs/assets/readme/synthetic_harness.png" alt="Synthetic evaluation harness results — not evidence" width="100%" />
</div>

> **NOT EVIDENCE.** The synthetic harness uses random synthetic embeddings to exercise splits, calibration, confidence intervals and metric code paths. It is not a face-model result and supports no accuracy claim.

| Harness check | Value |
|---|---:|
| Genuine pairs | 6,000 |
| Impostor pairs | 6,000 |
| FMR at calibrated threshold | 0.0 |
| FNMR at calibrated threshold | 0.0 |
| Rank-1 / Rank-5 (open set) | 1.0 / 1.0 |
| DIR @ FAR=1e-3 | 1.0 |
| Calibrated threshold (target FMR 1e-3) | 0.395263 |
| Validation identity split | train 86 · val 19 · test 15 |
| Evidence label | **not evidence** |

Source: [eval/results/synthetic-harness/metrics.json](eval/results/synthetic-harness/metrics.json) and [eval/results/synthetic-harness/calibration.json](eval/results/synthetic-harness/calibration.json). The synthetic harness remains **not evidence**; measured Stage-1 real-face results are reported above.

---

## ◈ // DASHBOARD

<div align="center">
<img src="docs/assets/readme/dashboard.png" alt="Idem Streamlit review dashboard" width="100%" />
</div>

Streamlit review dashboard running on a **stub demo database** with 7 simulated sources (6 cameras + 1 recorded drone). Because no calibration file is loaded, every decision is `uncertain` with reason `uncalibrated`; stub runs are labelled **not evidence**. The audit chain reports `OK`. Run it with `make dashboard`.

---

## ◈ // QUICKSTART

```bash
# Python 3.11+; default runtime is ONNX Runtime CPU-first
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
python scripts/fetch_models.py          # download pinned models and verify SHA256
make check                              # ruff + mypy + pytest + docs check
make demo                               # stub demo, labelled "not evidence"
make demo-multi                         # 6 simulated sources with stub models
make bench                              # CPU benchmark → eval/results/bench/bench.json
```

Run real models on approved local media:

```bash
python -m idem.pipeline.cli demo --source <clip_or_image_folder> --backend onnx \
  --gallery <folder_with_one_subfolder_per_identity> --consent \
  --calibration <path_to_calibration.json> --profile camera
```


Stage-1 evaluation (needs licensed data under gitignored `data/`; see [docs/DATASET_TERMS.md](docs/DATASET_TERMS.md) and [eval/README.md](eval/README.md)):

```bash
python scripts/run_face_eval.py \
  --images-dir data/celeba/img_align_celeba/img_align_celeba \
  --attributes data/celeba/list_attr_celeba.csv \
  --dataset celeba --run-id subset2000-v1 \
  --out eval/results/celeba-subset2000-v1 \
  --work-dir data/eval/celeba-subset2000-v1 \
  --seed 0 --target-fmr 0.001 --workers 14 --ort-threads 1 --bench-sample 200
```

Consented-set helpers: [docs/CONSENT_TEMPLATE.md](docs/CONSENT_TEMPLATE.md), `scripts/ingest_consented.py` (encrypts images with `IDEM_CONSENT_KEY`, builds identity-disjoint lists) and `scripts/delete_consented.py` (on consent withdrawal). Fine-tune on a cloud GPU is prepared in [notebooks/idem_finetune_colab.ipynb](notebooks/idem_finetune_colab.ipynb) and `scripts/finetune_mobilefacenet.py`, but is **BLOCKED_ON_USER** until the owner approves GPU training; see [docs/RUN_ON_CLOUD.md](docs/RUN_ON_CLOUD.md).

On Colab or Kaggle CPU, open [notebooks/idem_colab_eval.ipynb](notebooks/idem_colab_eval.ipynb) to run the same checks and benchmark on a clean clone. A recorded Colab CPU run is in [eval/results/colab/bench.json](eval/results/colab/bench.json) and [docs/RUN_ON_CLOUD.md](docs/RUN_ON_CLOUD.md).

Without a calibration file, thresholds stay null and the system returns `uncertain` with reason `uncalibrated`. It never emits `match` without calibration.

```bash
make api          # FastAPI server; set IDEM_SOURCE_TOKEN, IDEM_REVIEWER_TOKEN, IDEM_ADMIN_TOKEN
make dashboard    # Streamlit dashboard (IDEM_DB_PATH, IDEM_TEMPLATE_KEY)
make check-docs   # verify doc IDs, links, paths and schema sync
.venv/bin/python scripts/make_readme_assets.py   # regenerate README charts from recorded results
```

---

## ◈ // SECURITY & PRIVACY

| Control | Implementation |
|---|---|
| Template encryption | Fernet-encrypted 128-d templates in SQLite WAL; key read from `IDEM_TEMPLATE_KEY` environment variable |
| Audit integrity | SHA256 hash-chained audit log; `verify_audit_chain()` detects edits, and tamper tests cover it |
| API roles | Bearer tokens for source, reviewer and admin roles; missing or wrong role returns 401/403; tokens come from environment only |
| Data minimisation | No raw frames stored by default; retention purge supported; enrollment is consent-gated |
| Repo hygiene | `.gitignore` blocks face media, databases, `.onnx` weights and `.env`; no secrets or face data committed |
| Human review | Anomaly queue with review notes; no automated consequence from a face match alone |
| Drone scope | Recorded, authorised footage only; no pursuit, interception or enforcement |

Details: [docs/SECURITY.md](docs/SECURITY.md) · [docs/PRIVACY_AND_RETENTION.md](docs/PRIVACY_AND_RETENTION.md) · [docs/API.md](docs/API.md).

---

## ◈ // REPO MAP

```text
docs/                       Design docs 00–14, decisions, model cards, progress, final report
docs/assets/readme/         README visuals: hero, architecture, charts, dashboard screenshot
notebooks/                  idem_colab_eval.ipynb (clean-clone Colab CPU checks) · idem_finetune_colab.ipynb (resumable GPU fine-tune; BLOCKED_ON_USER)
configs/                    default.yaml, sources.yaml, zones.yaml, model_versions.yaml
models/MODELS.lock          Pinned model URLs, SHA256 hashes and licenses (weights ignored)
schemas/observation.schema.json
scripts/                    fetch_models.py, check_docs.py, make_splits.py, run_eval.py, run_face_eval.py,
                            ingest_consented.py, delete_consented.py, finetune_mobilefacenet.py (blocked),
                            run_scenarios.py, bench.py, make_readme_assets.py
src/idem/
  common/                   Config, errors, time, logging, observation model, decision policy
  ingestion/                File/folder, video, recorded-drone, synthetic adapters
  detection_quality/        Detector interface, YuNet, stub, quality gate
  alignment/                5-point similarity alignment to 112×112
  embedding/                Embedder interface, SFace, stub
  gallery/                  Identity templates and recent-observation TTL store
  matching/                 Cosine similarity and ranking
  decision/                 Calibrated policy loader and uncalibrated wrapper
  anomaly/                  Rules AN-01..AN-05 and source health monitor
  pipeline/                 Orchestration, IoU tracker, enrollment, CLI, factory
  storage/                  SQLite repo, encrypted templates, audit hash chain, retention
  api/                      FastAPI app with role tokens
  telemetry/                Stage timers, percentiles, RSS
  evaluation/               Splits, pairs, metrics, calibration, degradations, scenarios,
                            face runner, sanity checks, report/plot writer
dashboard/app.py            Streamlit audit dashboard
eval/                       Evaluation README, split files, recorded results (bench, colab, synthetic, scenarios,
                            celeba-subset2000-v1 report/metrics/plots)
tests/                      Unit, contract, property, integration, failure and security tests
```

Key references: [docs/00_project_charter.md](docs/00_project_charter.md) · [docs/14_open_decisions_and_assumptions.md](docs/14_open_decisions_and_assumptions.md) · [docs/decisions.md](docs/decisions.md) · [docs/07_decision_policy.md](docs/07_decision_policy.md) · [docs/07a_verification_policy_1to1.md](docs/07a_verification_policy_1to1.md) · [docs/08_anomaly_rules.md](docs/08_anomaly_rules.md) · [docs/06_observation_schema.md](docs/06_observation_schema.md) · [docs/RUN_ON_CLOUD.md](docs/RUN_ON_CLOUD.md).

---

## ◈ // ROADMAP

| Area | Status | Next gate |
|---|---|---|
| CPU pipeline (S1–S6) | Done | Keep green in CI |
| Unit, contract, property, failure, security tests | Done — 130 passing | Add tests with new behaviour |
| Local benchmark and synthetic scenario | Done and recorded | Re-run on hardware changes |
| Real-face Stage-1 evaluation (CelebA subset) | **Done — primary FNMR gate missed** (13.76% vs ≤ 5%); open-set rank-1 91.65% PASS | Review [REPORT.md](eval/results/celeba-subset2000-v1/REPORT.md); full set / unaligned originals not run |
| Fine-tune remedy (MobileFaceNet + ArcFace) | Script and notebook ready; **BLOCKED_ON_USER** (approval + GPU) | Approve GPU run on Colab/Kaggle T4; log attempt and re-evaluate on frozen split |
| LFW sanity benchmark | **Skipped** — official site unreachable, terms unclear | Owner decision on whether to include |
| Calibration on real validation pairs | Done on subset: validation-fitted thresholds (0.371719, margin 0.1) | Review calibration and open-set unknown FAR 26.96%; name approver (D-05) |
| 30-minute soak test | Not run | Measure RSS growth and stability after model decisions |
| INT8 quantisation | Not started | Only after gate pass: footprint ≤ 15 MB; FNMR drop ≤ 1 pt |
| Robustness and fairness slices | Stage-1 synthetic/coarse slices done (7/8 weak; 15 groups flagged) | Real-condition and consented demographic validation |
| Consented-set pilot and deletion workflow | Tooling ready (`ingest_consented.py`, `delete_consented.py`, consent template) | Complete privacy review and collect consented data |
| Hostel access verification | Design only | Separate consent, privacy and validation review |
| Recorded drone adapter | Implemented for recorded footage | Controlled authorised footage test |

---

## ◈ // TEAM & LICENSE

**Team members:** Arghya Bose · Akash Das · Aum Kumar Modi · Atul Tejaswi · Arindam Tripathi

**Under the guidance of:** Prof. Rajdeep Chatterjee

**License:** [Idem Group License](LICENSE). Copyright (c) 2026 Arghya Bose, Akash Das, Aum Kumar Modi, Atul Tejaswi and Arindam Tripathi, under the guidance of Prof. Rajdeep Chatterjee. **All rights reserved.** The group holds all rights to the source code, documentation, diagrams, evaluation results and visual assets in this repository. No part may be copied, modified, distributed or used without prior written permission from the group.

Third-party components keep their own licenses. YuNet and SFace model weights come from OpenCV Zoo under Apache-2.0 (YuNet upstream is MIT). Python dependencies keep their respective licenses.
