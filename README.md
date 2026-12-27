<div align="center">

<img src="docs/assets/readme/hero_futuristic.png" alt="Idem — futuristic multi-view face re-identification artwork" width="100%" />

# ⚡ I D E M ⚡

### MULTI-VIEW FACE RE-IDENTIFICATION // CPU-FIRST // AUDIT-READY

**Six cameras. One identity graph. Zero forced guesses.**

[![CI](https://img.shields.io/github/actions/workflow/status/Akash-Das26/Idem/ci.yml?branch=main&style=for-the-badge&label=ci&labelColor=070b17)](https://github.com/Akash-Das26/Idem/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11--3.13-22d3ee?style=for-the-badge&labelColor=070b17)
![Tests](https://img.shields.io/badge/tests-212%20passing-34d399?style=for-the-badge&labelColor=070b17)
![License](https://img.shields.io/badge/license-Idem%20Group%20License-f472b6?style=for-the-badge&labelColor=070b17)
![Status](https://img.shields.io/badge/status-prototype%20%C2%B7%20FNMR%20gate%20miss-f87171?style=for-the-badge&labelColor=070b17)
![Runtime](https://img.shields.io/badge/runtime-ONNX%20Runtime%20CPU-a78bfa?style=for-the-badge&labelColor=070b17)

</div>

> ### 🚨 REALITY CHECK // 2026-12-27
> **This is a verified CPU prototype, not a deployed face-recognition product.** Stage-1 evaluation now covers the **full 10,177-identity CelebA aligned dataset** (202,599 images). The YuNet + SFace baseline **misses two accuracy gates**: FNMR@FMR=1e-3 = **10.23%** against a target of ≤ 5%, and open-set rank-1 is **89.18%** against a target of ≥ 90%. Unknown-probe FAR is **60.53%** (flagged warning). Latency, RAM, footprint and throughput targets PASS on the target CPU. Robustness slices were run only on the 2,000-identity subset archive (7 of 8 weak); LFW sanity was **skipped** (terms unclear); unaligned originals were **not run**; GPU training (scratch by default, optional licence-screened pretrained init) is **BLOCKED_ON_USER** (owner approval + GPU). No model is approved for deployment. **Phases 0, 1, 2, 4 and 5 are complete** (notably gate/docs hygiene, resume-safe training script, separate cross-source linking calibration/evaluation tooling with linking off by default, source signing with key rotation and TLS guide, short live-stream CPU measurement and soak tooling). **Phase 3** now has an honest validation-only report: the full validation split gives FNMR@FMR=1e-3 **9.99%** FAIL and rank-1 **89.94%** FAIL, and cheap probes (SFace flip averaging 8.85%, GhostFaceNet 7.85%) also miss the gate; the test split was not re-evaluated. **Phase 6** (INT8 + 30-minute soak) stays blocked by its accuracy-gate precondition, and **Phase 7** has a prepared but unsigned checklist (`docs/16_people_legal_checklist.md`). Owner approvals still needed for GPU training, LFW, consented multi-source data and named legal/privacy/accuracy approvers; details in [docs/PROGRESS.md](docs/PROGRESS.md).

**Source of truth:** [face_reidentification_vision_blueprint.pdf](face_reidentification_vision_blueprint.pdf) · **Progress:** [docs/PROGRESS.md](docs/PROGRESS.md) · **Full report:** [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) · **Stage-1 full report:** [eval/results/celeba-full10177-v1/REPORT.md](eval/results/celeba-full10177-v1/REPORT.md) · **Subset archive:** [eval/results/celeba-subset2000-v1/REPORT.md](eval/results/celeba-subset2000-v1/REPORT.md) · **Validation-only report:** [eval/results/celeba-valonly-v1/REPORT.md](eval/results/celeba-valonly-v1/REPORT.md)

---

## ⚡ // 30-SECOND SCAN // ACTUAL MEASURED NUMBERS

| Signal | Actual result | Verdict |
|---|---|---|
| FNMR @ FMR=1e-3 (quality-passing test pairs) | **10.23%** · 95% CI [8.96%, 11.39%] | 🔴 **FAIL** — target ≤ 5% |
| FNMR @ FMR=1e-2 / 1e-4 | **6.79%** / **12.36%** | 🟣 reported |
| Open-set rank-1 / rank-5 | **89.18%** / **92.80%** · 22,796 known probes | 🔴 **FAIL** — target ≥ 90% |
| Unknown-probe FAR (frozen verification threshold) | **60.53%** · 1,790/2,957 | 🟡 **FLAGGED** warning |
| 1:N decisions over 28,877 non-gallery test images | match **64.65%** · no_match 11.60% · uncertain 23.57% · insufficient 0.18% | 🟣 match precision **98.03%** |
| Detection failure / quality rejection | 0.07% / 0.185% overall (test 0.06% / 0.170%) | 🟣 reported |
| Stage-1 latency p95 (200 faces, 2 ORT threads) | **28.18 ms** · p50 23.52 ms | 🟢 **PASS** — target ≤ 80 ms |
| Matching @ 10k templates p95 | **0.02 ms** | 🟢 **PASS** — target ≤ 5 ms |
| Model footprint (FP32 ONNX) | **38.93 MB** | 🟢 **PASS** — target ≤ 40 MB |
| Throughput estimate (single process) | **41.30 faces/s** | 🟢 **PASS estimate** — target ≥ 24 faces/s |
| Sanity checks | **7 pass · 0 fail · 1 skipped (LFW)** | 🟢 **PASS** (1 skipped) |
| Robustness / fairness slices | Full run: fairness 10 flags (9 groups); robustness skipped · subset archive: 7 of 8 weak | 🟡 reported |
| Tests / security scan | **223 tests pass** · bandit 0 medium/high · pip-audit 1 documented ignore (CVE-2026-137940, Pillow) | 🟢 **PASS** |
| Work-plan hardening (Phases 0, 1, 2, 4, 5) | **Done** · CI green on Python 3.11/3.12/3.13 · source signing + rotation + TLS guide · live CPU + soak tooling recorded · linking calibration/evaluation tooling (linking off) | 🟢 **DONE** (allowed scope) |

> 🎨 **About the hero image:** it is procedural futuristic artwork generated for this README. It is **illustrative, not evidence**. Every chart below is rendered from the committed result JSON files or real evaluation plots.

---

## ⚡ // WHAT IS IDEM

Idem is a modular, CPU-first face re-identification engine. It takes face observations from multiple cameras, recorded drones, image folders or synthetic test feeds, compares them across sources, and returns one of four honest outcomes with full provenance.

| Outcome | When it fires | What it means |
|---|---|---|
| 🟢 **MATCH** | Score passes a calibrated threshold **and** a margin over the second-best identity | A calibrated 1:N identification with a clear winner |
| 🩷 **NO MATCH** | Best score sits below the calibrated threshold | No enrolled identity fits in the gallery |
| 🟡 **UNCERTAIN** | Thresholds are uncalibrated, or the top-two margin is too thin | The system refuses to guess |
| 🟣 **INSUFFICIENT QUALITY** | Size, blur, pose, occlusion or confidence fails the quality gate | The face is rejected before matching |

A separate anomaly layer watches sequences across sources, flags conflicts for **human review**, and never marks anyone as guilty. The consent-based hostel access path is **design only** in this phase ([docs/12_hostel_biometric_design.md](docs/12_hostel_biometric_design.md)).

### 🧩 Core design rules

- **No forced binary.** `uncertain` and `insufficient_quality` are valid outputs. 🟡
- **Provenance or it didn't happen.** Every observation keeps `source_id`, `observation_id`, `timestamp`, `quality`, `model_version` and `provenance`. 🏷️
- **Similarity is not probability.** Scores become decisions only after validation-only calibration. 🎚️
- **Review, not enforcement.** Anomaly signals route to a person. They are never proof of wrongdoing. 🧑‍⚖️
- **Privacy by default.** Templates are encrypted at rest. Raw frames are not stored by default. No face data, model weights or secrets are committed. 🔐
- **No unmeasured claims.** Stub outputs are marked `not evidence`. Blocked gates are reported as blocked. 🧪

---

## 🛰️ // SYSTEM MAP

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

## 🧠 // SMALL THEORY DROP // 60-SECOND VERSION

| Concept | One-line theory | In Idem |
|---|---|---|
| **Embedding** | A face crop becomes a 128-d unit vector. The same person lands near the same direction in vector space. | SFace output, L2-normalized, float32 |
| **Cosine similarity** | For two unit vectors, cosine similarity is their dot product. It measures angle, not probability. | One matrix multiply against pre-normalized gallery templates |
| **Threshold + margin** | A match needs the top score above a cutoff **and** a safe gap above the runner-up. | Null thresholds return `uncertain` with reason `uncalibrated`; no silent default |
| **FMR / FNMR** | FMR = share of impostor pairs wrongly accepted. FNMR = share of genuine pairs wrongly rejected. Report both at a fixed operating point. | Calibration targets FMR on validation pairs only; test is held out |
| **Why precision can look high while FNMR is bad** | Precision asks “of matches, how many were right?” FNMR asks “of same-person pairs, how many did we reject?” A cautious threshold can keep precision high while rejecting many genuine pairs. | Match precision 98.03%, yet FNMR 10.23% — both are true. Unknown FAR 60.53% is the open-set risk. |
| **Quality gate** | Tiny, blurry, side-turned or occluded faces produce weak embeddings and false confidence. Reject early. | Size ratio, Laplacian blur, landmark pose, occlusion heuristic, detector confidence |
| **Anomaly layer** | One person appearing in two places in an impossible time is an inconsistency signal, not a verdict. | AN-01..AN-05 cross-observation checks → review queue |
| **Encrypted template + hash chain** | Encrypt stored templates so a leaked database is not a face database. Chain audit entries with SHA256 so edits break the chain. | Fernet key from `IDEM_TEMPLATE_KEY`; `verify_audit_chain()` detects tampering |
| **Provenance** | Every output must trace back to its input, model version and policy version. | Observation schema 0.1.1; `model_version`, `calibration_id`, `threshold_version` on records |

---

## 📊 // STAGE-1 MISSION CONTROL // ACTUAL RUN

> **Visual note:** the dashboard image above is the archived `subset2000-v1` visual. The tables below use the newer **full 10,177-identity run** (`full10177-v1`).

<div align="center">
<img src="docs/assets/readme/mission_control.png" alt="Archived subset Stage-1 mission control visual" width="100%" />
</div>

> **Development benchmark, possibly optimistic.** Run `full10177-v1`: all 10,177 identities, aligned `img_align_celeba` stills, 202,599 images, identity-disjoint splits **7,152 / 1,518 / 1,507** train / val / test, test **30,082 images** (1,507 test identities). Extraction took 3,954.881 s with 14 workers; the full run used `--skip-robustness`, so robustness slices come from the subset archive. Raw images and embeddings stay in gitignored `data/`; only metrics, IDs, hashes, plots and report are committed.

**Run facts:** 12,000 held-out test pairs (6,000 genuine + 6,000 impostor; 5,980 / 5,978 quality-passing) · open-set gallery 1,205 identities · 22,796 known probes · 2,957 unknown probes · frozen validation threshold **0.377642**, margin **0.08** · `split_hash` and pair hashes match the committed split files.

| Verification gate (test, validation-fitted thresholds) | Result | Status |
|---|---|---|
| FNMR @ FMR=1e-3, quality-passing pairs (ROC) | **10.23%** [8.96%, 11.39%] (5,980 genuine / 5,978 impostor pairs) | 🔴 **FAIL** (target ≤ 5%) |
| FNMR @ FMR=1e-2 / 1e-4, quality-passing pairs | 6.79% / 12.36% | 🟣 reported |
| Frozen validation threshold 0.377642, margin 0.08 | test FMR 0.067% [0.016%, 0.149%] · test FNMR 10.54% [9.28%, 11.71%] | 🟣 reported |
| Open-set rank-1 (quality-passing probes) | **89.18%** (22,796 known probes, 1,205 gallery identities) · rank-5 92.80% | 🔴 **FAIL** (target ≥ 90%) |
| Open-set unknown-probe FAR at frozen threshold | **60.53%** (1,790/2,957) — warning | 🟡 flagged |
| DIR@FAR=1e-3; 1:N decision outcomes (28,877 non-gallery test images) | 8.89%; match 64.65% (precision 98.03%), no_match 11.60%, uncertain 23.57%, insufficient_quality 0.18% | 🟣 reported |
| Detection failure / quality rejection | 138/202,599 (0.068%; test 19/30,082 = 0.063%); quality rejection 0.185% overall, 0.170% test | 🟣 reported |

> **Read this before quoting numbers:** SFace pretraining may overlap CelebA, so results may be optimistic. Celebrity aligned stills are not CCTV, hostel or drone footage. The full aligned dataset is measured, but unaligned originals are not. The baseline fails two accuracy gates and must not be deployed.

---

## 🧪 // VERIFICATION // REALITY CHECK

> **Visual note:** this dashboard image is the archived subset visual; the table and captions below use the full run.

<div align="center">
<img src="docs/assets/readme/verification_dashboard.png" alt="Archived subset verification dashboard" width="100%" />
</div>

| Validation-fitted target | Threshold | All-pairs test FNMR / FMR | Quality-passing test FNMR / FMR |
|---|---:|---|---|
| FMR = 1e-2 | 0.305919 | 7.50% / 0.83% | 7.19% / 0.84% |
| FMR = 1e-3 | 0.377642 | 10.83% / 0.07% | 10.54% / 0.067% |
| FMR = 1e-4 | 0.458649 | 18.12% / 0.00% | 17.84% / 0.00% |

<div align="center">
<img src="docs/assets/readme/actual_roc.png" alt="Actual ROC curve from the Stage-1 test run" width="49%" />
<img src="docs/assets/readme/actual_score_histogram.png" alt="Actual genuine vs impostor score histogram from the Stage-1 test run" width="49%" />
</div>

<p align="center"><sub>Plot images above are archived subset visuals; the full-run ROC/DET SVG plots are in <a href="eval/results/celeba-full10177-v1/">eval/results/celeba-full10177-v1/</a>. The SVG writer no longer emits duplicate <code>font-size</code> attributes.</sub></p>

### ✅ Sanity checks // Section 5

| Check | Result | Detail |
|---|---|---|
| Self-match | 🟢 PASS | min cosine ≥ 0.999 |
| Pair / identity leakage | 🟢 PASS | 0 overlaps |
| Split + pair determinism | 🟢 PASS | hashes identical |
| Embedding determinism | 🟢 PASS | max abs diff 0.0 |
| OpenCV preprocessing parity | 🟢 PASS | cosine 0.9999991 |
| Shuffled-label negative control | 🟢 PASS | FNMR 0.996 / FMR 0.0035 |
| LFW sanity benchmark | 🟡 SKIPPED | official site unreachable, terms unclear |

---

## 🎯 // DECISION FLOW // FOUR HONEST OUTCOMES

<div align="center">
<img src="docs/assets/readme/decision_flow.png" alt="Actual 1:N decision flow and reason codes" width="100%" />
</div>

> **Visual note:** the decision-flow image above is the archived subset visual; the table below is the full run.

| Decision outcome (28,877 non-gallery test queries) | Count | Share | Mean what |
|---|---:|---:|---|
| 🟢 MATCH | 18,670 | 64.65% | clears calibrated threshold + margin; precision 98.03% (18,302 correct, 368 false) |
| 🩷 NO MATCH | 3,351 | 11.60% | below threshold; 630 false non-matches among genuine pairs |
| 🟡 UNCERTAIN | 6,805 | 23.57% | top candidates too close; system refuses to guess |
| 🟣 INSUFFICIENT QUALITY | 51 | 0.18% | rejected before matching |

**Unknown probes through the 1:N policy:** 6,035 unknown queries → 257 matched (**4.26%**), 3,357 uncertain (55.63%), 2,416 no-match (40.03%), 5 insufficient (0.08%). The verification-threshold unknown-probe FAR of **60.53%** (1,790/2,957) is a warning: review the threshold and margin before any candidate-search use.

---

## 🌪️ // ROBUSTNESS // 8 SYNTHETIC STRESS SLICES (SUBSET ARCHIVE)

> **Scope:** the full 10,177-identity run skipped robustness (`--skip-robustness`). The table and plot below are measured on the `subset2000-v1` test split (6,567 images).

<div align="center">
<img src="docs/assets/readme/robustness_heatmap.png" alt="Synthetic robustness slices from the subset archive" width="100%" />
</div>

| Slice (synthetic degradation, test images) | FNMR @ frozen threshold | FMR | Quality rejection | Detection failure | Flag |
|---|---:|---:|---:|---:|---|
| gaussian_blur | 28.45% | 0.20% | 8.16% | 0.14% | 🟡 weak |
| occlusion | **29.08%** | 0.18% | 2.54% | 1.14% | 🟡 weak |
| motion_blur | 19.47% | **1.65%** | 1.63% | 0.32% | 🟡 weak |
| jpeg_q25 | 15.97% | 0.13% | 0.18% | 0.11% | 🟢 not flagged |
| downscale_0.5 | 15.22% | 0.22% | 0.78% | 0.08% | 🟡 weak |
| brightness_contrast | 14.80% | 0.17% | 0.40% | 0.29% | 🟡 weak |
| rotate_10 | 13.33% | 0.15% | 0.26% | 0.11% | 🟡 weak |
| perspective | 12.60% | 0.18% | 0.24% | 0.08% | 🟡 weak |

> **Theory drop:** Gaussian blur removes the high-frequency detail around eyes and jaw that the embedding relies on. The quality gate rejects 8.16% of blurred images, but 28.45% of the remaining genuine pairs still fail — rejection alone does not save accuracy. Occlusion is the hardest slice at 29.08% FNMR. Full slice tables: [robustness.json](eval/results/celeba-subset2000-v1/robustness.json) and REPORT.md section 6.1.

---

## 🧬 // FAIRNESS // COARSE ATTRIBUTE SLICES

> **Visual note:** the fairness chart above is the archived subset visual. The table below uses the full 10,177-identity run.

<div align="center">
<img src="docs/assets/readme/fairness_slices.png" alt="Coarse fairness slices from the subset archive" width="100%" />
</div>

| Flagged group (full run) | Metric | Group rate | Overall rate | Ratio | Pair count |
|---|---|---:|---:|---:|---:|
| Blurry · positive | FMR | 0.516% | 0.0669% | ×7.70 | 388 |
| Blurry · positive | FNMR | 21.87% | 10.54% | ×2.08 | 407 |
| Receding_Hairline · positive | FMR | 0.207% | 0.0669% | ×3.09 | 483 |
| Wearing_Necktie · positive | FMR | 0.206% | 0.0669% | ×3.08 | 486 |
| Attractive · positive | FMR | 0.143% | 0.0669% | ×2.14 | 2,789 |
| Young · negative | FMR | 0.130% | 0.0669% | ×1.94 | 1,538 |
| Bangs · positive | FMR | 0.119% | 0.0669% | ×1.78 | 841 |
| Blond_Hair · positive | FMR | 0.116% | 0.0669% | ×1.73 | 866 |
| Oval_Face · positive | FMR | 0.106% | 0.0669% | ×1.58 | 1,887 |
| Smiling · positive | FMR | 0.101% | 0.0669% | ×1.51 | 2,979 |

> **Caveat:** 40 coarse CelebA attributes measured on the full run, **10 flags across 9 groups** at >1.5× the overall FNMR or FMR. Labels are coarse CelebA annotations, not a demographic fairness claim. Real consent-based demographic validation is still required.

---

## ⚡ // EFFICIENCY // CPU-FIRST GAUGES

> **Visual note:** the gauges image is the archived subset visual; full-run values are in the table below.

<div align="center">
<img src="docs/assets/readme/efficiency_gauges.png" alt="CPU efficiency gauges from the subset archive" width="100%" />
</div>

**Benchmark machine:** AMD Ryzen 7 8840HS (16 logical cores), 30.63 GB RAM, Linux x86_64, Python 3.12.3, ONNX Runtime 1.32.0, 2 intra-op threads, 20 timed runs after warm-up. Source: [eval/results/bench/bench.json](eval/results/bench/bench.json).

### Latency vs gate

| Measurement | p50 | p95 | Gate | Status |
|---|---:|---:|---|---|
| YuNet detect (320×240 input, 640×640 model input) | 9.936 ms | 13.439 ms | — | stage metric |
| SFace embed (112×112 crop) | 11.866 ms | 15.443 ms | — | stage metric |
| Detect → decision (benchmark stage sum) | — | **28.882 ms** | ≤ 80 ms per face | 🟢 **PASS** on target CPU |
| Detect → decision (Stage-1 probe, 200 faces) | 23.521 ms | **28.181 ms** | ≤ 80 ms per face | 🟢 **PASS** on target CPU |
| Matching @ 1,000 templates | 0.007 ms | 0.008 ms | — | scale check |
| Matching @ 10,000 templates | 0.018 ms | 0.020 ms | ≤ 5 ms | 🟢 **PASS** |
| Model footprint (FP32) | 38.93 MB | — | ≤ 40 MB | 🟢 **PASS** |
| Process RSS (benchmark / Stage-1 probe) | 278.75 / 488.30 MB | — | < 800 MB budget | 🟢 **PASS** |

<div align="center">
<img src="docs/assets/readme/matching_scale.png" alt="Gallery matching latency at 1k and 10k templates" width="49%" />
<img src="docs/assets/readme/throughput.png" alt="Throughput capacity and resource budget" width="49%" />
</div>

| Throughput estimate | Value | Note |
|---|---:|---|
| Demand for 6 sources @ 4 fps | 24.00 faces/s | One face per frame assumption |
| Estimated capacity (benchmark stage sum) | 34.62 faces/s | `1000 / (detect_p95 + embed_p95)`; excludes tracking and I/O |
| Estimated capacity (Stage-1 probe) | 41.30 faces/s | Single-process estimate; full extraction 51.23 images/s with 14 workers (3,954.881 s) |
| Estimated headroom | +44% (benchmark) / +72% (Stage-1) | Estimates only; see the short live-stream measurement below |

<details>
<summary><b>📈 Raw stage latency and DET plots (actual run)</b></summary>
<br />
<div align="center">
<img src="docs/assets/readme/actual_latency_bars.png" alt="Actual Stage-1 latency bars" width="49%" />
<img src="docs/assets/readme/actual_det.png" alt="Actual Stage-1 DET curve" width="49%" />
</div>
</details>

**Short live-stream CPU measurement (Phase 5.2, synthetic clips — performance only, not accuracy evidence).** Recorded 2026-12-27 on Windows 11, 16 logical cores, Python 3.12.4, ONNX Runtime CPU: 6 recorded synthetic clips (generated non-real portrait, gitignored) played by `RealtimePacedAdapter` at 4 fps per source for 15 s, one pipeline per source in one process with shared detector/embedder sessions, 360 frames / 360 faces detected / 36 decisions. Wall 14.886 s (24.18 frames/s), 0 late frames, 0 errors; process CPU 43.734 s = **18.36% of the 16-core machine (293.79% of one core)**; RSS 168.29 → 313.47 MB, peak **433.93 MB**. Gate target is CPU < 70% without a stated denominator and RAM < 800 MB; this short run passes RAM and is below 70% of the machine, but it is not the 30-minute full-model soak. Source: [eval/results/live-stream/live_cpu.json](eval/results/live-stream/live_cpu.json) and [eval/results/live-stream/README.md](eval/results/live-stream/README.md).

**Soak smoke runs (Phase 5.3).** `scripts/soak_test.py` ran for 60 s on 2026-12-27 with 0 errors and 0 unhealthy sources: ONNX synthetic frames RSS 172.39 → 172.77 MB (+0.22%, 0 faces detected) and stub RSS 94.81 → 94.88 MB (+0.07%). Both are labelled not evidence; the 30-minute full-model soak gate was **not run**. Sources: [eval/results/soak/README.md](eval/results/soak/README.md).

**Cloud CPU verification (Colab).** A clean clone was installed and verified on a free Colab CPU runtime (2 vCPU Intel Xeon @ 2.20 GHz, 12.67 GB RAM, Python 3.13.18) on 2026-12-19: lint, format, mypy, docs check, tests (122 at that run; 212 now), both stub demos, the synthetic anomaly scenario (5/5 recall) and the synthetic harness all passed. Efficiency on that 2-vCPU runtime: matching @ 10k p95 **0.637 ms** (PASS) and RSS **231.86 MB** (PASS), but detect → decision p95 **89.33 ms** and estimated capacity **11.19 faces/s** do **not** meet the 80 ms and 24 faces/s targets. Reproduce with [notebooks/idem_colab_eval.ipynb](notebooks/idem_colab_eval.ipynb); recorded output: [eval/results/colab/bench.json](eval/results/colab/bench.json).

---

## 🧠 // MODEL PICK & COMPARISON MATRIX

> **Visual note:** the matrix image is the archived subset visual; full-run results are in the tables above.

<div align="center">
<img src="docs/assets/readme/comparison_matrix.png" alt="Model and data comparison matrix from the subset archive" width="100%" />
</div>

| Slot | Selected baseline | Version | Footprint | License | Challenger status |
|---|---|---|---:|---|---|
| Detector | YuNet 2023mar (OpenCV Zoo) | `yunet-2023mar@8f2383e4` | 0.233 MB | Apache-2.0 (upstream MIT) | SCRFD-500M not evaluated |
| Embedder | SFace 2021dec (OpenCV Zoo) | `sface-2021dec@0ba9fbfa` | 38.696 MB | Apache-2.0 | MobileFaceNet + ArcFace training script + notebook ready (random init by default; optional licence-screened pretrained init); **BLOCKED_ON_USER** (approval + GPU) |

Hashes and source URLs are pinned in [models/MODELS.lock](models/MODELS.lock) and verified locally (`fetch_models.py --verify` passed for both weights). Weights are fetched by `scripts/fetch_models.py` and are not committed. Model cards: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

> **Theory drop // why not just add more thresholds?** The threshold sets the FMR/FNMR trade-off, but it cannot create separation between genuine and impostor score distributions. The test histogram shows overlap around the frozen threshold (0.372); the real remedy is a stronger embedding (train a new embedder or retrain from pretrained weights), better detector/alignment, or per-profile calibration — not a magic cutoff.

**Next measured attempt:** GPU training of MobileFaceNet + ArcFace on the frozen split (Colab/Kaggle T4 with owner approval), log every attempt, and re-evaluate on the same held-out test set. Training starts from random weights by default (scratch, not a fine-tune); `--init-weights` can start from licence-screened pretrained weights. This local machine has no GPU, so GPU training remains blocked. Validation-only Phase 3 work on 2026-12-27 confirmed the gap (val FNMR@1e-3 9.99%, rank-1 89.94%; see [eval/results/celeba-valonly-v1/REPORT.md](eval/results/celeba-valonly-v1/REPORT.md)); until a challenger passes, no test challenger is shown as a result.

---

## 🔐 // ANOMALY LAYER & PRIVACY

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

**Synthetic scenario (`synthetic-multi-source-v1`, seed 0):** 5 injected anomalies · 5 predicted · **5/5 matched** · recall **1.00** · false alerts **0** · false-alert rate **0.00**. Source: [eval/results/scenarios/metrics.json](eval/results/scenarios/metrics.json). This checks rule implementation and review routing, not real-world anomaly prevalence. Anomalies are review signals, never proof of wrongdoing.

| Control | Implementation |
|---|---|
| Template encryption | Fernet-encrypted 128-d templates in SQLite WAL; key read from `IDEM_TEMPLATE_KEY` environment variable |
| Audit integrity | SHA256 hash-chained audit log; `verify_audit_chain()` detects edits, and tamper tests cover it |
| API roles | Bearer tokens for source, reviewer and admin roles; missing or wrong role returns 401/403; tokens come from environment only |
| Source signing & TLS | `POST /v1/observations` requires `X-Idem-Key-Id`, `X-Idem-Timestamp` and `X-Idem-Signature` (HMAC-SHA256 over method, path, timestamp, exact body); multiple keys for rotation, timestamp skew limit, replay window; API refuses to start without configured keys. TLS reverse-proxy templates are in `docs/15_source_signing_and_tls.md` (not tested against a live proxy) |
| Data minimisation | No raw frames stored by default; retention purge supported; enrollment is consent-gated |
| Repo hygiene | `.gitignore` blocks face media, databases, `.onnx` weights and `.env`; no secrets or face data committed |
| Human review | Anomaly queue with review notes; no automated consequence from a face match alone |
| Drone scope | Recorded, authorised footage only; no pursuit, interception or enforcement |

Details: [docs/SECURITY.md](docs/SECURITY.md) · [docs/PRIVACY_AND_RETENTION.md](docs/PRIVACY_AND_RETENTION.md) · [docs/API.md](docs/API.md).

**Deep-scan hardening:** expired tracks emit before eviction; failed sources flush their tracks before the next source starts; per-source duplicate/drop counters drive health; SHA1 uses `usedforsecurity=False`; model download enforces HTTPS and verifies SHA256 before replacing a model file; SQL uses fixed clauses with bound params; SVG plots emit valid XML without duplicate attributes; gallery/API enrollment rejects empty, ragged or mixed-dimension embeddings; template encryption and decryption reject empty/non-finite arrays; encryption failure leaves old templates intact; gallery enroll/delete and anomaly reviews write their audit row in the same transaction; no-match decisions do not store the top candidate as a matched identity; malformed non-ASCII bearer tokens return 403, not 500; consent ingestion pre-checks duplicate bytes before writing ciphertext and rejects the repository root as output; deletion requires every supplied selector; failed-source health is isolated; retention days reject negative values; source signing with key rotation, timestamp skew and replay windows is enforced and fails closed on missing keys; stub decisions no longer enter the recent-observation store; bandit reports **0 High / 0 Medium**; pip-audit reports **1 documented ignored CVE** (CVE-2026-137940 in Pillow 13.0.0; no fixed PyPI release; ImageMath unused); **223 tests pass** (ruff, format, mypy and docs check pass).

---

## 🧪 // EVALUATION HARNESS // NOT EVIDENCE

<div align="center">
<img src="docs/assets/readme/synthetic_harness.png" alt="Synthetic evaluation harness results — not evidence" width="100%" />
</div>

> 🚫 **NOT EVIDENCE.** The synthetic harness uses random synthetic embeddings to exercise splits, calibration, confidence intervals and metric code paths. It is not a face-model result and supports no accuracy claim. FMR/FNMR of 0.0 here carry no accuracy meaning.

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

Source: [eval/results/synthetic-harness/metrics.json](eval/results/synthetic-harness/metrics.json) and [eval/results/synthetic-harness/calibration.json](eval/results/synthetic-harness/calibration.json).

---

## 🖥️ // DASHBOARD SCREENSHOT

<div align="center">
<img src="docs/assets/readme/dashboard.png" alt="Idem Streamlit review dashboard screenshot" width="100%" />
</div>

Actual local screenshot of the Streamlit review dashboard running on a **stub demo database** with 7 simulated sources (6 cameras + 1 recorded drone). Because no calibration file is loaded, every decision is `uncertain` with reason `uncalibrated`; stub runs are labelled **not evidence**. The audit chain reports `OK`. Run it with `make dashboard`.

---

## 🚀 // QUICKSTART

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
python scripts/measure_live_cpu.py --clips-dir data/live_stream/clips --synthetic-clips  # short live CPU measurement
python scripts/soak_test.py --minutes 1 --backend onnx                                # short soak smoke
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
  --identities data/celeba/Anno/identity_CelebA.txt \
  --attributes data/celeba/list_attr_celeba.csv \
  --dataset celeba --run-id full10177-v1 \
  --out eval/results/celeba-full10177-v1 \
  --work-dir data/eval/celeba-full10177-v1 \
  --seed 0 --target-fmr 0.001 --workers 14 --ort-threads 1 --bench-sample 200 \
  --skip-robustness
```

Add `--max-identities 2000` and change the run/output paths to reproduce the `subset2000-v1` archive (including its 8 robustness slices). The full run takes about 66 minutes for extraction on the target 16-thread CPU; re-evaluation from saved faces takes about 86 seconds.

Consented-set helpers: [docs/CONSENT_TEMPLATE.md](docs/CONSENT_TEMPLATE.md), `scripts/ingest_consented.py` (encrypts images with `IDEM_CONSENT_KEY`, builds identity-disjoint lists) and `scripts/delete_consented.py` (on consent withdrawal). GPU training is prepared in [notebooks/idem_finetune_colab.ipynb](notebooks/idem_finetune_colab.ipynb) and `scripts/finetune_mobilefacenet.py` (scratch by default, optional licence-screened `--init-weights`), but is **BLOCKED_ON_USER** until the owner approves GPU training; see [docs/RUN_ON_CLOUD.md](docs/RUN_ON_CLOUD.md).

On Colab or Kaggle CPU, open [notebooks/idem_colab_eval.ipynb](notebooks/idem_colab_eval.ipynb) to run the same checks and benchmark on a clean clone. A recorded Colab CPU run is in [eval/results/colab/bench.json](eval/results/colab/bench.json) and [docs/RUN_ON_CLOUD.md](docs/RUN_ON_CLOUD.md).

Without a calibration file, thresholds stay null and the system returns `uncertain` with reason `uncalibrated`. It never emits `match` without calibration.

```bash
make api          # FastAPI server; set IDEM_SOURCE_TOKEN, IDEM_REVIEWER_TOKEN, IDEM_ADMIN_TOKEN, IDEM_SOURCE_SIGNING_KEYS
make dashboard    # Streamlit dashboard (IDEM_DB_PATH, IDEM_TEMPLATE_KEY)
make check-docs   # verify doc IDs, links, paths and schema sync
.venv/bin/python scripts/make_readme_assets.py   # regenerate README charts from recorded results
```

---

## 🧭 // FULL GATE SCOREBOARD

| Gate | Target | Measured / status detail | Verdict |
|---|---|---|---|
| Verification FNMR @ FMR=1e-3 | ≤ 5% on held-out quality-passing test pairs | **10.23%** [8.96%, 11.39%] on the full CelebA aligned set; FNMR@1e-2 6.79%, @1e-4 12.36%; frozen threshold 0.377642 gives test FMR 0.067%, FNMR 10.54% | 🔴 **FAIL** |
| Open-set rank-1 | ≥ 90% on quality-passing probes | **89.18%** (22,796 known probes); rank-5 92.80%; unknown-probe FAR at frozen threshold **60.53%** (warning) | 🔴 **FAIL** (unknown FAR flagged) |
| Latency p95 (detect → decision) | ≤ 80 ms per face | 28.18 ms full-run probe · 28.88 ms benchmark · 89.33 ms on 2-vCPU Colab | 🟢 **PASS** on target CPU |
| Matching @ 10k gallery | ≤ 5 ms | p50 0.018 ms · p95 0.020 ms | 🟢 **PASS** |
| Model footprint (FP32) | ≤ 40 MB | 38.929 MB | 🟢 **PASS** |
| Throughput 6 sources × 4 fps | 24 faces/s required; sustained CPU < 70%; RAM < 800 MB | 41.30 faces/s full-run estimate · 34.62 benchmark estimate · RSS 488.30 MB probe (isolated child) · short 15 s live run (6 synthetic clips @ 4 fps): 18.36% of 16-core machine (293.79% of one core), RSS peak 433.93 MB, 24.18 frames/s, 0 late/errors | 🟢 **PASS estimate + short live run** / 30-min soak **NOT RUN** |
| Detection failure / quality rejection | Report both | 0.068% detection failure (138/202,599; test 0.063%) · 0.185% quality rejection overall (0.170% test) | 🟣 **REPORTED** |
| Robustness slices | Per-slice report, none omitted | Subset archive only (full run skipped robustness): 8 synthetic slices; 7 flagged weak (gaussian_blur 28.45%, occlusion 29.08%, motion_blur 19.47%, downscale_0.5 15.22%, brightness_contrast 14.80%, rotate_10 13.33%, perspective 12.60%) | 🟡 **REPORTED / weak** |
| Fairness slices | Per-attribute report; >1.5x flagged | 40 attributes; 10 flags across 9 groups (coarse labels; full run) | 🟡 **REPORTED** (indicative) |
| Sanity checks (Section 5) | All applicable pass | 7 pass · 0 fail · 1 skipped (LFW) | 🟢 **PASS** (1 skipped) |
| Calibration procedure | Fit on validation only; test touched once | Thresholds fit on val pairs only; frozen threshold 0.377642; margin 0.08 | 🟢 **PASS** |
| Security and privacy | Tamper and role tests pass | 223 tests pass · audit chain verifies · source signing tests pass · bandit 0 medium/high · pip-audit 1 documented ignore | 🟢 **PASS** |
| Source payload signing | Signed posts, key rotation, replay protection | HMAC-SHA256 headers over method, path, timestamp and exact body; multiple keys for rotation; skew limit; replay window; fail-closed startup; 1 MiB body cap; unit and API tests pass; TLS guide templates not tested against a live proxy | 🟢 **PASS** |
| Anomaly layer (synthetic) | Recall ≥ 0.90 · false alerts ≤ 0.05 | 1.00 / 0.00 | 🟢 **PASS** (synthetic) |
| INT8 quantisation | ≤ 15 MB · FNMR drop ≤ 1 pt | Not produced | ⚪ **NOT STARTED** |
| Stability 30-minute soak | RSS growth ≤ 10% | 60 s smoke runs passed with 0 errors (RSS +0.07% stub, +0.22% ONNX synthetic frames); 30-min full-model soak not run | ⚪ **NOT MEASURED** (full gate) |

Stage-1 numbers cover the full 10,177-identity CelebA aligned dataset; robustness slices remain on the 2,000-identity subset archive ([docs/DATASET_TERMS.md](docs/DATASET_TERMS.md) records the non-commercial research terms). Unaligned originals, LFW sanity benchmark (skipped; terms unclear), consented-set evaluation and GPU fine-tune remain open owner decisions. The baseline fails two accuracy gates and must not be deployed.

**Work-plan progress (2026-12-27):** Phases 0, 1, 2, 4 and 5 are complete on `main`; CI passes on Python 3.11, 3.12 and 3.13. Phase 3 has an honest validation-only report (test split not re-evaluated): validation FNMR@FMR=1e-3 9.99% FAIL, rank-1 89.94% FAIL; no cheap option reached the gate, and GPU training/LFW remain blocked on approval. Phase 6 stays blocked by the accuracy-gate precondition; Phase 7 checklist `docs/16_people_legal_checklist.md` is prepared but unsigned; consented multi-source production calibration for Phase 4 is blocked on approved data (linking stays off). Details and next actions are in [docs/PROGRESS.md](docs/PROGRESS.md).

---

## 🗺️ // REPO MAP

```text
docs/                       Design docs 00–16, decisions, model cards, progress, final report, people/legal checklist
docs/assets/readme/         README visuals: futuristic hero, dashboards, charts, artwork, dashboard screenshot
notebooks/                  idem_colab_eval.ipynb (clean-clone Colab CPU checks) · idem_finetune_colab.ipynb (resumable GPU training, scratch or pretrained init; BLOCKED_ON_USER)
configs/                    default.yaml, sources.yaml, zones.yaml, model_versions.yaml
models/MODELS.lock          Pinned model URLs, SHA256 hashes and licenses (weights ignored)
schemas/observation.schema.json
scripts/                    fetch_models.py, check_docs.py, make_splits.py, run_eval.py, run_face_eval.py,
                            ingest_consented.py, delete_consented.py, finetune_mobilefacenet.py (blocked),
                            run_scenarios.py, bench.py, make_readme_assets.py, make_readme_visuals.py,
                            measure_live_cpu.py, soak_test.py, make_demo_stream_clips.py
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
  api/                      FastAPI app with role tokens and HMAC source signing
  telemetry/                Stage timers, percentiles, RSS
  evaluation/               Splits, pairs, metrics, calibration, degradations, scenarios,
                            face runner, sanity checks, report/plot writer
dashboard/app.py            Streamlit audit dashboard
eval/                       Evaluation README, split files, recorded results (bench, colab, synthetic, scenarios, live-stream, soak,
                            celeba-full10177-v1, celeba-valonly-v1 and celeba-subset2000-v1 reports/metrics/plots)
tests/                      Unit, contract, property, integration, failure and security tests
```

Key references: [docs/00_project_charter.md](docs/00_project_charter.md) · [docs/14_open_decisions_and_assumptions.md](docs/14_open_decisions_and_assumptions.md) · [docs/decisions.md](docs/decisions.md) · [docs/07_decision_policy.md](docs/07_decision_policy.md) · [docs/07a_verification_policy_1to1.md](docs/07a_verification_policy_1to1.md) · [docs/08_anomaly_rules.md](docs/08_anomaly_rules.md) · [docs/06_observation_schema.md](docs/06_observation_schema.md) · [docs/RUN_ON_CLOUD.md](docs/RUN_ON_CLOUD.md).

---

## 🛣️ // ROADMAP

| Area | Status | Next gate |
|---|---|---|
| CPU pipeline (S1–S6) | Done | Keep green in CI |
| Work-plan engineering hardening (Phases 0, 1, 2, 4, 5) | **Done** — gate/docs hygiene, resume-safe training script with licence-checked pretrained init, separate linking calibration/evaluation tooling with linking off, HMAC source signing + rotation + TLS guide, live CPU measurement and soak script with recorded smoke runs | Phase 3 honest validation report filed; Phases 6/7 and production linking calibration remain blocked on gates, approvals and signatures (see [docs/PROGRESS.md](docs/PROGRESS.md)) |
| Unit, contract, property, failure, security tests | Done — 223 passing | Add tests with new behaviour |
| Local benchmark and synthetic scenario | Done and recorded | Re-run on hardware changes |
| Real-face Stage-1 evaluation (full CelebA aligned set) | **Done — two accuracy gates missed**: FNMR 10.23% vs ≤ 5%; open-set rank-1 89.18% vs ≥ 90% | Review [REPORT.md](eval/results/celeba-full10177-v1/REPORT.md); unaligned originals not run |
| Phase 3 validation-only check (test split untouched) | **Done — gates still fail**: val FNMR@FMR=1e-3 9.99%, rank-1 89.94%; cheap probes SFace flip 8.85%, GhostFaceNet 7.85% FNMR; direct resize rejected | Review [validation report](eval/results/celeba-valonly-v1/REPORT.md); approve GPU training or model change before any test re-run |
| Training remedy (MobileFaceNet + ArcFace) | Phase 2 done: script and notebook ready (scratch by default; optional licence-screened pretrained init; mid-epoch resume fixed; synthetic CPU smoke test recorded); **BLOCKED_ON_USER** (approval + GPU) | Approve GPU run on Colab/Kaggle T4; log attempt and re-evaluate on frozen split |
| Detector / per-profile calibration remedies | Not attempted yet | Try SCRFD or detector input settings and camera/drone profile calibration before training |
| LFW sanity benchmark | **Skipped** — official site unreachable, terms unclear | Owner decision on whether to include |
| Calibration on real validation pairs | Full run: validation-fitted threshold 0.377642, margin 0.08 | Review calibration and open-set unknown FAR 60.53%; name approver (D-05) |
| Live-stream CPU measurement | **Done (Phase 5.2)** — short 15 s run on 6 recorded synthetic clips @ 4 fps: 24.18 frames/s, 0 late/errors, 18.36% of 16-core machine CPU, peak RSS 433.93 MB (synthetic clips, performance only) | Re-run on approved recorded footage; full 30-min soak after gates |
| 30-minute soak test | Script and RSS/error tracking added (Phase 5.3); 60 s smoke runs passed with 0 errors (RSS +0.07% stub, +0.22% ONNX synthetic frames); 30-min full-model soak not run (Phase 6 blocked by accuracy gates) | Run full-model soak after accuracy gates pass |
| Source payload signing and TLS | **Done (Phase 5.1)** — HMAC-SHA256 signing, key rotation, timestamp skew limit, replay window and fail-closed startup; TLS deployment guide added (templates not tested against a live proxy) | Configure keys/TLS; decide shared replay store and per-source key binding |
| Cross-source linking calibration | **Phase 4 tooling done** — separate link provenance/calibration storage, false/missed link metrics, non-transitivity/time-window tests and AN-01 conflict test; linking stays off (`t_link: null`) | Collect approved consented multi-source data; fit and store a separate link calibration (development measures are not cross-camera evidence) |
| INT8 quantisation | Not started | Only after gate pass: footprint ≤ 15 MB; FNMR drop ≤ 1 pt |
| Robustness and fairness slices | Subset robustness 7/8 weak; full-run fairness 10 flags (9 groups) | Real-condition and consented demographic validation |
| Consented-set pilot and deletion workflow | Tooling ready (`ingest_consented.py`, `delete_consented.py`, consent template); Phase 7 checklist prepared but unsigned (`docs/16_people_legal_checklist.md`) | Complete privacy/legal review and name approvers; collect consented data only after sign-off |
| Hostel access verification | Design only | Separate consent, privacy and validation review |
| Recorded drone adapter | Implemented for recorded footage | Controlled authorised footage test |

---

## 👥 // TEAM & LICENSE

**Team members:** Arghya Bose · Akash Das · Aum Kumar Modi · Atul Tejaswi · Arindam Tripathi

**Under the guidance of:** Prof. Rajdeep Chatterjee

**License:** [Idem Group License](LICENSE). Copyright (c) 2026 Arghya Bose, Akash Das, Aum Kumar Modi, Atul Tejaswi and Arindam Tripathi, under the guidance of Prof. Rajdeep Chatterjee. **All rights reserved.** The group holds all rights to the source code, documentation, diagrams, evaluation results and visual assets in this repository. No part may be copied, modified, distributed or used without prior written permission from the group.

Third-party components keep their own licenses. YuNet and SFace model weights come from OpenCV Zoo under Apache-2.0 (YuNet upstream is MIT). Python dependencies keep their respective licenses.
