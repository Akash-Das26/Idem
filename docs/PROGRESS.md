# Progress

**Status (2026-12-20):** S1–S6 implementation, local verification and clean-clone Colab CPU verification are complete. Stage-1 evaluation ran on the full 10,177-identity CelebA aligned dataset (202,599 images): the baseline **fails two accuracy gates** (FNMR 10.23% at FMR=1e-3 vs <= 5%; open-set rank-1 89.18% vs >= 90%) while passing latency p95 (28.18 ms), RAM, footprint and throughput targets. Full-run robustness slices were skipped; they remain on the 2,000-identity subset archive (7/8 weak). LFW sanity benchmark, unaligned originals, consented-set evaluation and GPU fine-tune are not done; the fine-tune script and notebook are ready but **BLOCKED_ON_USER** on owner approval and GPU access (no local GPU or PyTorch). No deployed model exists. 2026-12-27 work-plan hardening (Phases 0, 1, 2, 5) is complete on `main`: gate/docs hygiene, resume-safe training script, source payload signing + TLS guide, live-stream CPU measurement and soak tooling. Phases 3, 4 calibration data, 6 gates and 7 approvals remain blocked/not approved; the 30-minute soak and INT8 are not run.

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
  - [x] Stage-1 archive run `subset2000-v1` (2,000/10,177 identities selected with seed 99; identity-disjoint splits built with seed 0; splits 1,379/282/339; 8 robustness slices): outputs in `eval/results/celeba-subset2000-v1/`
  - [x] Stage-1 full run `full10177-v1` (all 10,177 identities, 202,599 images; splits 7,152/1,518/1,507; `--skip-robustness`): outputs in `eval/results/celeba-full10177-v1/`
  - [x] consented-set tooling: `scripts/ingest_consented.py`, `scripts/delete_consented.py`, `docs/CONSENT_TEMPLATE.md`
  - [x] resumable training script/notebook prepared (`scripts/finetune_mobilefacenet.py`, `notebooks/idem_finetune_colab.ipynb`); default random init (scratch training, not a fine-tune), optional licence-screened `--init-weights`; resume fixed for mid-epoch checkpoints; not run on real data
  - [ ] BLOCKED_ON_USER: unaligned-original run; LFW decision; GPU training approval and GPU hardware
- [x] S4 Multi-camera: 6 source specs, shared gallery, IoU tracking + quality-weighted aggregation, cross-source linking (non-transitive), source-health monitor, adaptive sampling, duplicate/backpressure counters, per-source isolation.
- [x] S5 Drone adapter: recorded-only adapter with mobile metadata, stricter drone quality profile, clock-offset/out-of-order time handling, drone degradations defined.
- [x] S6 Anomaly layer, dashboard, hardening: rules AN-01..AN-05 with exclusion gate and explanations, review queue, FastAPI roles, hash-chained audit log, encrypted SQLite templates, retention purge, tests, docs; source signing/key rotation added in Phase 5. 30-min full-model soak not run (short soak script smoke runs only).
- [x] Path C hostel: design only in `docs/12_hostel_biometric_design.md`; not implemented.

## Blocked tasks (work plan section 7)

The work plan approval table says: when CelebA data is not provided, do Phases 0, 1, 2 and 5. Those phases are complete. The remaining phases stay blocked or not approved:

| Phase | Status | Why blocked / what is needed |
|---|---|---|
| 3 Accuracy gap | NOT STARTED | CelebA data NOT PROVIDED to this session; GPU training NOT APPROVED; LFW NOT APPROVED. No validation-only option comparison, training attempt or gate re-run was done. Needs licensed local CelebA data and owner approvals. |
| 4 Cross-source linking | NOT STARTED | Consented multi-source data collection NOT APPROVED. No linking calibration or evaluation was run; shipped `t_link` remains null. Needs approved consented multi-source data before calibration. |
| 6 INT8 + 30-minute soak | NOT RUN | Only allowed after the accuracy gates pass (Phase 6 precondition); both accuracy gates are still missed. Short 60 s soak smoke runs only (`eval/results/soak/`). Needs a gate pass plus approval. |
| 7 People/legal work | CHECKLISTS ONLY | Named approver NOT NAMED; no privacy/legal sign-off. Existing checklists, consent template and consented-data scripts are left in place; no data was collected and no hostel or live-drone path was implemented or piloted. Needs named owner/legal reviewers and approvals. |

## Gate results (latest)

Measured on the full CelebA aligned dataset `full10177-v1`: all 10,177 identities, 202,599 images, test 30,082 images, 6,000 genuine + 6,000 impostor pairs per split. Report: `eval/results/celeba-full10177-v1/REPORT.md`. Robustness slices were skipped on the full run and remain in the `subset2000-v1` archive (2,000 identities, 39,632 images, 6,567 test images). These are development-benchmark numbers on celebrity stills (possible pretraining overlap) and do not prove transfer to CCTV, hostel or drone data.

| Gate | Target | Measured | Status |
|---|---|---|---|
| Verification FNMR @ FMR=1e-3 | <= 5% on held-out quality-passing test pairs | **10.23%** (95% CI 8.96–11.39%, ROC threshold); FNMR@1e-2 6.79%, @1e-4 12.36%; frozen validation threshold 0.377642 gives test FMR 0.067%, FNMR 10.54% | **FAIL** |
| Open-set rank-1 | >= 90% on quality-passing probes | **89.18%** (22,796 known probes, 1,205 gallery identities); rank-5 92.80%; unknown-probe FAR at frozen threshold 60.53% (warning); DIR@FAR=1e-3 8.89% | **FAIL** (unknown FAR flagged) |
| Latency p95 (CPU) | <= 80 ms/face detect-to-decision | 28.181 ms p95 (p50 23.521 ms; 200 faces, spawned single-process probe, 2 ORT threads, Ryzen 7 8840HS) | PASS |
| Matching at 10k gallery | <= 5 ms | 0.02 ms p95, 0.018 ms p50 (pre-normalized matmul, `eval/results/bench/bench.json`) | PASS |
| Throughput 6 sources @ 4 fps | CPU < 70%, RAM < 800 MB | Single-process capacity estimate 41.30 faces/s vs 24 required (full extraction 51.23 images/s with 14 workers; excludes tracking/DB/network); RSS 488.30 MB on isolated probe; short 15 s live run (6 recorded synthetic clips @ 4 fps, Windows 11 16 logical cores, ONNX): 24.18 frames/s, 360/360 faces, 0 late/errors, CPU 293.79% of one core = 18.36% of machine, peak RSS 433.93 MB (synthetic clips, performance only; `eval/results/live-stream/live_cpu.json`); 30-min full-model soak not run | PASS estimate + short live run; 30-min soak NOT RUN |
| Model footprint FP32 | <= 40 MB | 38.929 MB (YuNet 0.233 + SFace 38.696) | PASS |
| Detection and quality stats | Report failures and rejection | Detection failures 138/202,599 (0.068%; test 19/30,082 = 0.063%); quality rejection 0.185% overall, 0.170% test | REPORTED |
| Robustness slices | Per-slice report, none omitted | Subset archive only (full run skipped): 8 synthetic slices, 7 flagged weak: gaussian_blur (FNMR 28.45%, quality rejection 8.16%), occlusion (29.08%, 2.54%), motion_blur (19.47%, FMR 1.65%), downscale_0.5 (15.22%), brightness_contrast (14.80%), rotate_10 (13.33%), perspective (12.60%); jpeg_q25 15.97% not flagged | REPORTED / weak (subset only) |
| Fairness slices | Per-attribute report; >1.5x overall flagged | Full run: 40 attributes; 10 flags across 9 groups (coarse labels; e.g. Blurry FMR 0.516%, Blurry FNMR 21.87%, Receding_Hairline FMR 0.207%) | REPORTED (indicative only) |
| Sanity checks (Section 5) | All applicable checks pass | 7 passed, 0 failed, 1 skipped (LFW: official site unreachable, terms unclear) | PASS (1 skipped) |
| Calibration | Fit on validation only; test touched once | Thresholds fit on 5,973 genuine / 5,969 impostor val pairs; test 5,980/5,978; frozen threshold 0.377642; margin 0.08 | PASS (procedure) |
| INT8 footprint/accuracy | <= 15 MB; FNMR drop <= 1% abs | Not produced (needs a gate pass and separate quantisation run) | NOT STARTED |
| Stability 30-min soak | No crash; RSS growth <= 10% | Full 30-min run not run. 60 s smoke runs passed with 0 errors: ONNX synthetic frames RSS 172.39 -> 172.77 MB (+0.22%, 0 faces, 6,000 frames), stub 94.81 -> 94.88 MB (+0.07%, 5,820 decisions) (`eval/results/soak/`) | NOT MEASURED (full gate) |
| Anomaly layer | Recall >= 90%; benign false-alert <= 5% | Synthetic scenario: recall 1.0 (5/5), false-alert 0.0 | PASS (synthetic scenario) |
| Security | Encrypted templates, audit chain verifies, no raw frames, tests pass | 212 tests pass; tamper tests pass; HMAC source signing, rotation, replay window and fail-closed startup tested; TLS templates not tested against a live proxy; no raw frames by default | PASS |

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
| 2026-12-20 | Stage-1 full-dataset evaluation `full10177-v1` | All 10,177 identities, 202,599 aligned images, 14 workers (3,954.881 s extraction); validation-fitted threshold frozen; test evaluated once; fairness 40 attributes; robustness skipped on full run | FNMR@FMR=1e-3 10.23% FAIL (target <= 5%); open-set rank-1 89.18% FAIL (target >= 90%); unknown FAR 60.53%; latency p95 28.181 ms, RSS 488.30 MB, footprint 38.929 MB, throughput 41.30 faces/s PASS; fairness 10 flags (9 groups); sanity 7 pass, 1 skipped. Report: `eval/results/celeba-full10177-v1/REPORT.md` |
| 2026-12-20 | Evaluation harness probe isolation fix | Ran full-run latency/RSS probe in a spawned child so loaded evaluation arrays do not inflate peak RSS; re-evaluated from saved faces in 86.3 s | Peak RSS moved from 1,466.75 MB (contaminated parent peak) to 488.30 MB PASS; all metric values unchanged; full report regenerated |
| 2026-12-27 | Repository/gate hygiene (Phases 0-1) | Fixed check_docs for gitignored runtime dirs, added mypy + check_docs to CI, cross-platform RSS helpers, roadmap/D-25 seed wording, owner-approved pip-audit ignore for CVE-2026-137940 (Pillow 13.0.0, no fixed PyPI release, ImageMath unused) | All gates pass locally on Windows 3.12 (ruff, format, mypy, docs check, pip-audit with documented ignore, tests); truth source for counts updated at session end |
| 2026-12-27 | Training script resume fix + CPU smoke test (Phase 2) | Checkpoints now record `epoch_completed`, `batch_in_epoch`, `stale_epochs`, loss totals and RNG states; deterministic per-epoch batch order is sliced on resume; optional `--init-weights` with mandatory licence id and SHA256; legacy ONNX exporter | Tiny synthetic CPU smoke test (no real faces, **not evidence**): `--max-hours 0.0002` stopped after batch 1/6 (epoch 0 mid-epoch), `--resume` skipped that batch, completed epoch 0 at step 6 and epochs 1-3 to step 24; ONNX parity min cosine 1.0; pretrained-init path recorded `init_mode=pretrained` + SHA256; missing licence refused. Details: `docs/RUN_ON_CLOUD.md` |
| 2026-12-27 | Source signing + key rotation + TLS guide (Phase 5.1) | Added HMAC-SHA256 headers on `POST /v1/observations` (`X-Idem-Key-Id`, `X-Idem-Timestamp`, `X-Idem-Signature`), env key map, multi-key rotation, timestamp skew + in-memory replay window, 1 MiB body cap, fail-closed startup; tests and TLS reverse-proxy templates (D-36) | Unit + API tests pass (round trip, tamper, unknown key, stale/future, replay, rotation, invalid env); schema stays 0.1.1; TLS guide not exercised against a real proxy |
| 2026-12-27 | CI verification | GitHub Actions `ci` run [52104255212](https://github.com/Akash-Das26/Idem/actions/runs/52104255212) on commit `cc8df06` | Completed `success` for the workflow matrix (Python 3.11, 3.12, 3.13): ruff, format, mypy, docs check, pip-audit with documented ignore, schema check and pytest |
| 2026-12-27 | Live-stream CPU measurement + soak script (Phase 5.2-5.3) | `RealtimePacedAdapter`, `current_rss_mb`, `scripts/measure_live_cpu.py`, `scripts/soak_test.py`, `scripts/make_demo_stream_clips.py`; stub decisions no longer retained in recent-observation store (D-37) | Machine: Windows 11, 16 logical cores, Python 3.12.4. Live run on 6 synthetic clips @ 4 fps for 15 s (ONNX, not accuracy evidence): 360 frames, 360 faces, 36 decisions, 0 late/errors, 24.18 frames/s, CPU 18.36% of machine (293.79% of one core), peak RSS 433.93 MB. Soak 60 s smoke: stub RSS +0.07%, 0 errors/5,820 decisions; ONNX synthetic frames RSS +0.22%, 0 errors/6,000 frames/0 faces. 30-min full-model soak still not run. Outputs under `eval/results/live-stream/` and `eval/results/soak/` |

## NEXT ACTIONS FOR USER

1. Review the Stage-1 full report (`eval/results/celeba-full10177-v1/REPORT.md`) and `docs/MODEL_CARD.md`: two accuracy gates are missed, so do not deploy the baseline.
2. Decide on the next remedy: approve the GPU training run (run `notebooks/idem_finetune_colab.ipynb` on Colab/Kaggle T4; scratch by default or supply licence-screened pretrained init weights), and/or ask for a detector/SCRFD and per-profile calibration attempt. This local machine has no GPU; GPU training is still blocked on approval.
3. Decide whether LFW needs to be included despite the unclear terms and unreachable official site (currently skipped, D-27).
4. Decide whether to obtain unaligned in-the-wild CelebA originals for a second-domain run; the full aligned 10,177-identity set is now measured.
5. Review the calibration (threshold 0.377642, margin 0.08) and the open-set unknown-probe FAR 60.53% / 23.57% uncertain decisions; name an approver (D-05) before any candidate-search use.
6. For consented pilots, use `docs/CONSENT_TEMPLATE.md`, `scripts/ingest_consented.py` and `scripts/delete_consented.py`; complete the privacy review in `docs/02_lawful_use_privacy_plan.md`.
7. Approve INT8 quantisation and the 30-minute full-model soak only after the accuracy gate passes; the scripts are ready (`scripts/soak_test.py`).
8. For any non-local API use, configure TLS and source signing keys using `docs/15_source_signing_and_tls.md`; decide on a shared replay store and per-source key binding.
9. To unblock Phases 3, 4, 6 and 7 per the work plan approval table: provide licensed local CelebA data, approve or reject GPU training and LFW, approve or reject consented multi-source collection, and name the accuracy-target approver.
