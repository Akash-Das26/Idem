<div align="center">

<img src="docs/assets/readme/hero.png" alt="Idem — abstract multi-view biometric mesh" width="100%" />

# IDEM

### MULTI-VIEW FACE RE-IDENTIFICATION // CPU-FIRST // AUDIT-READY

**Six cameras. One identity graph. Zero forced guesses.**

[![CI](https://img.shields.io/github/actions/workflow/status/Akash-Das26/Idem/ci.yml?branch=main&style=flat-square&label=ci&labelColor=070b17)](https://github.com/Akash-Das26/Idem/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11--3.13-22d3ee?style=flat-square&labelColor=070b17)
![Tests](https://img.shields.io/badge/tests-122%20passing-34d399?style=flat-square&labelColor=070b17)
![License](https://img.shields.io/badge/license-Idem%20Group%20License-f472b6?style=flat-square&labelColor=070b17)
![Status](https://img.shields.io/badge/status-prototype%20%C2%B7%20real--face%20eval%20pending-fbbf24?style=flat-square&labelColor=070b17)

</div>

> **Prototype status.** S1–S6 implementation is complete and verified on local CPU. Real-face accuracy evaluation is **blocked on dataset license review and approval**. No real personal data was downloaded or processed. Every accuracy gate that needs real faces stays marked **not measured**.

**Source of truth:** [`face_reidentification_vision_blueprint.pdf`](face_reidentification_vision_blueprint.pdf) · **Progress:** [`docs/PROGRESS.md`](docs/PROGRESS.md) · **Full report:** [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md)

---

## ◈ // WHAT IS IDEM

Idem is a modular, CPU-first face re-identification engine. It takes face observations from multiple cameras, recorded drones, image folders or synthetic test feeds, compares them across sources, and returns one of four honest outcomes with full provenance.

| Outcome | When it fires | What it means |
|---|---|---|
| **MATCH** | Score passes a calibrated threshold **and** a margin over the second-best identity | A calibrated 1:N identification with a clear winner |
| **NO MATCH** | Best score sits below the calibrated threshold | No enrolled identity fits in the gallery |
| **UNCERTAIN** | Thresholds are uncalibrated, or the top-two margin is too thin | The system refuses to guess |
| **INSUFFICIENT QUALITY** | Size, blur, pose, occlusion or confidence fails the quality gate | The face is rejected before matching |

A separate anomaly layer watches sequences across sources, flags conflicts for **human review**, and never marks anyone as guilty. The consent-based hostel access path is **design only** in this phase ([`docs/12_hostel_biometric_design.md`](docs/12_hostel_biometric_design.md)).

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
| Evaluation | `src/idem/evaluation/` | Seeded identity-disjoint splits, pairs, FMR/FNMR, ROC/DET, rank-k, DIR@FAR, bootstrap CI, calibration, degradations, scenarios |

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

## ◈ // MEASURED TELEMETRY

**Benchmark machine:** AMD Ryzen 7 8840HS (16 logical cores), 30.63 GB RAM, Linux x86_64, Python 3.12.3, ONNX Runtime 1.32.0, 2 intra-op threads, 20 timed runs after warm-up. Source: [`eval/results/bench/bench.json`](eval/results/bench/bench.json).

<div align="center">
<img src="docs/assets/readme/latency.png" alt="Measured latency on CPU" width="100%" />
</div>

### Latency vs gate

| Measurement | p50 | p95 | Gate | Status |
|---|---:|---:|---|---|
| YuNet detect (320×240 input, 640×640 model input) | 9.936 ms | 13.439 ms | — | stage metric |
| SFace embed (112×112 crop) | 11.866 ms | 15.443 ms | — | stage metric |
| Detect → decision (stage sum) | — | **28.882 ms** | ≤ 80 ms per face | **PASS** on target CPU |
| Matching @ 1,000 templates | 0.007 ms | 0.008 ms | — | scale check |
| Matching @ 10,000 templates | 0.018 ms | 0.020 ms | ≤ 5 ms | **PASS** |
| Model footprint (FP32) | 38.93 MB | — | ≤ 40 MB | **PASS** |
| Process RSS | 278.75 MB | — | < 800 MB budget | **PASS** |

<div align="center">
<img src="docs/assets/readme/matching_scale.png" alt="Gallery matching latency at 1k and 10k templates" width="100%" />
</div>

<div align="center">
<img src="docs/assets/readme/throughput.png" alt="Throughput capacity and resource budget" width="100%" />
</div>

| Throughput estimate | Value | Note |
|---|---:|---|
| Demand for 6 sources @ 4 fps | 24.00 faces/s | One face per frame assumption |
| Estimated capacity | 34.62 faces/s | `1000 / (detect_p95 + embed_p95)`; excludes tracking and I/O |
| Estimated headroom | +44% | Estimate only; sustained live-stream CPU was **not measured** |

**Cloud CPU verification (Colab).** A clean clone was installed and verified on a free Colab CPU runtime (2 vCPU Intel Xeon @ 2.20 GHz, 12.67 GB RAM, Python 3.13.18) on 2026-12-19: lint, format, mypy, docs check, 122 tests, both stub demos, the synthetic anomaly scenario (5/5 recall) and the synthetic harness all passed. Efficiency on that 2-vCPU runtime: matching @ 10k p95 **0.637 ms** (PASS) and RSS **231.86 MB** (PASS), but detect → decision p95 **89.33 ms** and estimated capacity **11.19 faces/s** do **not** meet the 80 ms and 24 faces/s targets. Reproduce with [`notebooks/idem_colab_eval.ipynb`](notebooks/idem_colab_eval.ipynb); recorded output: [`eval/results/colab/bench.json`](eval/results/colab/bench.json).

**Comparison of model candidates**

| Slot | Selected baseline | Version | Footprint | License | Challenger status |
|---|---|---|---:|---|---|
| Detector | YuNet 2023mar (OpenCV Zoo) | `yunet-2023mar@8f2383e4` | 0.233 MB | Apache-2.0 (upstream MIT) | SCRFD-500M not evaluated |
| Embedder | SFace 2021dec (OpenCV Zoo) | `sface-2021dec@0ba9fbfa` | 38.696 MB | Apache-2.0 | MobileFaceNet / ArcFace fine-tune not started |

Hashes and source URLs are pinned in [`models/MODELS.lock`](models/MODELS.lock). Weights are fetched by `scripts/fetch_models.py` and are not committed. Model cards: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

## ◈ // GATE SCOREBOARD

<div align="center">
<img src="docs/assets/readme/gates.png" alt="Idem gate scoreboard" width="100%" />
</div>

| Gate | Target | Measured / status detail | Status |
|---|---|---|---|
| Latency p95 (detect → decision) | ≤ 80 ms per face | 28.88 ms target CPU · 89.33 ms on 2-vCPU Colab | **PASS** on target CPU |
| Matching @ 10k gallery | ≤ 5 ms | p50 0.018 ms · p95 0.020 ms | **PASS** |
| Model footprint (FP32) | ≤ 40 MB | 38.93 MB | **PASS** |
| Security and privacy | Tamper and role tests pass | 122 tests pass · audit chain verifies | **PASS** |
| Anomaly layer (synthetic) | Recall ≥ 0.90 · false alerts ≤ 0.05 | 1.00 / 0.00 | **PASS** (synthetic) |
| Throughput 6 sources × 4 fps | 24 faces/s required | 34.62 est. · live CPU not measured | **PARTIAL** |
| Calibration procedure | Fit on validation only | Harness follows procedure · real data pending | **PARTIAL** |
| Verification FNMR @ FMR=1e-3 | ≤ 5% | Real faces not measured | **BLOCKED** |
| Open-set rank-1 | ≥ 90% | Real faces not measured | **BLOCKED** |
| INT8 quantisation | ≤ 15 MB · FNMR drop ≤ 1 pt | Not produced | **NOT STARTED** |
| Robustness slices | Per-slice report | Not measured | **NOT MEASURED** |
| 30-minute stability soak | RSS growth ≤ 10% | Not run | **NOT MEASURED** |
| Fairness slices | Demographic slices reported | Not measured | **NOT MEASURED** |

Real-face accuracy gates wait on the license screen in [`docs/DATASET_TERMS.md`](docs/DATASET_TERMS.md) and approved data access.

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

Source: [`eval/results/scenarios/metrics.json`](eval/results/scenarios/metrics.json) and [`eval/results/scenarios/scenario.json`](eval/results/scenarios/scenario.json). This synthetic scenario checks rule implementation and review routing, not real-world anomaly prevalence. Anomalies are review signals, never proof of wrongdoing.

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

Source: [`eval/results/synthetic-harness/metrics.json`](eval/results/synthetic-harness/metrics.json) and [`eval/results/synthetic-harness/calibration.json`](eval/results/synthetic-harness/calibration.json). Real-face embeddings, robustness slices and fairness slices are not measured.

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

On Colab or Kaggle CPU, open [`notebooks/idem_colab_eval.ipynb`](notebooks/idem_colab_eval.ipynb) to run the same checks and benchmark on a clean clone. A recorded Colab CPU run is in [`eval/results/colab/bench.json`](eval/results/colab/bench.json) and [`docs/RUN_ON_CLOUD.md`](docs/RUN_ON_CLOUD.md).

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

Details: [`docs/SECURITY.md`](docs/SECURITY.md) · [`docs/PRIVACY_AND_RETENTION.md`](docs/PRIVACY_AND_RETENTION.md) · [`docs/API.md`](docs/API.md).

---

## ◈ // REPO MAP

```text
docs/                       Design docs 00–14, decisions, model cards, progress, final report
docs/assets/readme/         README visuals: hero, architecture, charts, dashboard screenshot
notebooks/                  idem_colab_eval.ipynb — clean-clone Colab CPU checks and benchmark
configs/                    default.yaml, sources.yaml, zones.yaml, model_versions.yaml
models/MODELS.lock          Pinned model URLs, SHA256 hashes and licenses (weights ignored)
schemas/observation.schema.json
scripts/                    fetch_models.py, check_docs.py, make_splits.py, run_eval.py,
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
  evaluation/               Splits, pairs, metrics, calibration, degradations, scenarios
dashboard/app.py            Streamlit audit dashboard
eval/                       Evaluation docs, splits placeholder and recorded results
tests/                      Unit, contract, property, integration, failure and security tests
```

Key references: [`docs/00_project_charter.md`](docs/00_project_charter.md) · [`docs/14_open_decisions_and_assumptions.md`](docs/14_open_decisions_and_assumptions.md) · [`docs/decisions.md`](docs/decisions.md) · [`docs/07_decision_policy.md`](docs/07_decision_policy.md) · [`docs/07a_verification_policy_1to1.md`](docs/07a_verification_policy_1to1.md) · [`docs/08_anomaly_rules.md`](docs/08_anomaly_rules.md) · [`docs/06_observation_schema.md`](docs/06_observation_schema.md) · [`docs/RUN_ON_CLOUD.md`](docs/RUN_ON_CLOUD.md).

---

## ◈ // ROADMAP

| Area | Status | Next gate |
|---|---|---|
| CPU pipeline (S1–S6) | Done | Keep green in CI |
| Unit, contract, property, failure, security tests | Done — 122 passing | Add tests with new behaviour |
| Local benchmark and synthetic scenario | Done and recorded | Re-run on hardware changes |
| Real-face evaluation (CelebA or consented clips) | **Blocked** — licence screen and approval | Complete [`docs/DATASET_TERMS.md`](docs/DATASET_TERMS.md), run `scripts/run_eval.py` |
| Calibration on real validation pairs | **Blocked** on real data | Review calibration output, run demo with calibration file |
| 30-minute soak test | Not run | Measure RSS growth and stability |
| INT8 quantisation | Not started | Footprint ≤ 15 MB; FNMR drop ≤ 1 pt on validation |
| Robotic/condition slices and fairness slices | Not measured | Per-slice report on approved data |
| Hostel access verification | Design only | Separate consent, privacy and validation review |
| Recorded drone adapter | Implemented for recorded footage | Controlled authorised footage test |

---

## ◈ // TEAM & LICENSE

**Team members:** Arghya Bose · Akash Das · Aum Kumar Modi · Atul Tejaswi · Arindam Tripathi

**Under the guidance of:** Prof. Rajdeep Chatterjee

**License:** [Idem Group License](LICENSE). Copyright (c) 2026 Arghya Bose, Akash Das, Aum Kumar Modi, Atul Tejaswi and Arindam Tripathi, under the guidance of Prof. Rajdeep Chatterjee. **All rights reserved.** The group holds all rights to the source code, documentation, diagrams, evaluation results and visual assets in this repository. No part may be copied, modified, distributed or used without prior written permission from the group.

Third-party components keep their own licenses. YuNet and SFace model weights come from OpenCV Zoo under Apache-2.0 (YuNet upstream is MIT). Python dependencies keep their respective licenses.
