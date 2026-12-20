# Evaluation Report — celeba

Run ID: `full10177-v1` · Date: 2026-12-20T18:28:33.107538+00:00 · Evidence label: **measured run (development benchmark, possibly optimistic)**

> **Verdict:** Does not meet all gates on development data: Verification FNMR @ FMR=1e-3 (quality-passing test pairs, ROC threshold); Open-set Rank-1 (quality-passing probes).

## 1. Run metadata

| Item | Value |
|---|---|
| Git commit | `d78d0bfd0f9f560d6d4b2f163ac416fad03c968c` |
| Config hash | `dba393b3ad02887f78b363aac6c85c9448c24709cd1b95a3f00ea7441f3fbd1d` |
| Dataset | celeba |
| Images processed | 202599 |
| Identities | 10177 |
| Subset | full dataset; splits: 7152/1518/1507 identities train/val/test |
| Model versions | {'detector': 'yunet-2023mar@8f2383e4', 'embedder': 'sface-2021dec@0ba9fbfa', 'quality_gate': 'quality-0.1.0', 'normalizer': 'align-112@0.1.0'} |
| Split hash (seed 0) | `19b1b73615571bca0feca1c939ca8ba306f999395b86cb1a004c660d27a8d338` |
| Pair file hashes | val `64c6cf4ae35d9fd0aed6babeb3df88fa77c21e85db379a81cf5e8b12ec248b34` · test `7f604d9e921a18f8b1e6a9372c996c1b84cbc07ad976e308cb913f61cd1a3824` |
| Hardware | AMD Ryzen 7 8840HS w/ Radeon 780M Graphics (16 logical), 30.63 GB RAM, Python 3.12.3 |
| Extraction | 3954.881 s, 14 workers, ORT threads/worker 1 |
| Threshold | calibrated on validation only at FMR=0.001; calibration_id `thr-20261220-5237be30` |
| Calibration margin | 0.08 (max validation uncertain rate 0.2) |

## 2. Gate table

| Gate | Target | Measured | Status |
|---|---|---|---|
| Verification FNMR @ FMR=1e-3 (quality-passing test pairs, ROC threshold) | <= 5% | 10.23% (95% CI conditional on threshold [8.96%, 11.39%]) | **FAIL** |
| Verification FNMR @ FMR=1e-2 and 1e-4 (quality-passing, ROC) | report both | 1e-2: 6.79% · 1e-4: 12.36% | **REPORTED** |
| Frozen validation threshold operating point (test) | FMR near 1e-3, report FMR and FNMR | threshold 0.3776; test FMR 0.067% [0.016%, 0.149%]; test FNMR 10.54% [9.279%, 11.707%] | **REPORTED** |
| Open-set Rank-1 (quality-passing probes) | >= 90% | 89.18% (22796 known probes) | **FAIL** |
| Latency p95 detect-to-decision (CPU, single process) | <= 80 ms/face | 28.181 ms (p50 23.521 ms; 200 faces, 2 ORT threads) | **PASS** |
| Model footprint FP32 | <= 40 MB | 38.929 MB | **PASS** |
| Peak RAM (single process probe) | <= 800 MB | 488.3 MB (main 488.3 MB) | **PASS** |
| Throughput estimate (single process, 24 faces/s target) | >= 24 faces/s | 41.30 faces/s (excludes tracking/DB/network) | **PASS** |
| INT8 footprint/accuracy | <= 15 MB; FNMR drop <= 1 pt | not produced (needs separate quantisation run) | **NOT STARTED** |
| Robustness slices | per-slice report; weak slices flagged | 0 slices; weak: none | **NOT RUN** |
| Fairness slices | per-attribute report; >1.5x overall flagged | 40 attributes; flagged groups: 10 | **REPORTED** |
| Sanity checks (Section 5) | all applicable checks pass | 7 passed, 0 failed, 1 skipped (LFW terms unclear) | **PASS** |
| Calibration uses validation only; test opened once | fit on val only | thresholds fitted on 5973 genuine / 5969 impostor val pairs | **PASS** |

## 3. Detection and quality-gate stats

| Split | Images | Faces found | No face / decode error | Detection failure rate | Insufficient quality | Low quality | Usable | Quality-passing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 202599 | 202461 | 138 | 0.07% | 0.12% | 0.01% | 99.81% | 99.81% |
| train | 141964 | 141867 | 97 | 0.07% | 0.12% | 0.01% | 99.80% | 99.81% |
| val | 30553 | 30531 | 22 | 0.07% | 0.11% | 0.01% | 99.80% | 99.82% |
| test | 30082 | 30063 | 19 | 0.06% | 0.11% | 0.01% | 99.82% | 99.83% |

Detection failures (no face found or decode error) are kept in the pair lists. In the **all pairs** view they count as non-match / insufficient quality; the **quality-passing** view keeps only pairs where both images passed the quality gate.

## 4. Verification and open-set results

### 4.1 Verification (identity-disjoint test pairs, thresholds fitted on validation)

| Target FMR | Val threshold | View | Genuine pairs | Impostor pairs | FNMR (95% CI) | FMR (95% CI) |
|---|---:|---|---:|---:|---|---|
| 1e-2 | 0.305919 | all pairs (failures count as fail) | 6000 | 6000 | 7.50% [6.38%, 8.70%] | 0.83% [0.60%, 1.07%] |
| 1e-2 | 0.305919 | quality-passing only | 5980 | 5978 | 7.19% [6.18%, 8.21%] | 0.84% [0.61%, 1.08%] |
| 1e-3 | 0.377642 | all pairs (failures count as fail) | 6000 | 6000 | 10.83% [9.55%, 12.24%] | 0.07% [0.02%, 0.13%] |
| 1e-3 | 0.377642 | quality-passing only | 5980 | 5978 | 10.54% [9.28%, 11.71%] | 0.07% [0.02%, 0.15%] |
| 1e-4 | 0.458649 | all pairs (failures count as fail) | 6000 | 6000 | 18.12% [16.58%, 19.61%] | 0.00% [0.00%, 0.00%] |
| 1e-4 | 0.458649 | quality-passing only | 5980 | 5978 | 17.84% [16.39%, 19.22%] | 0.00% [0.00%, 0.00%] |

Pair counts: val {'total': 12000, 'genuine': 6000, 'impostor': 6000, 'quality_passing_genuine': 5973, 'quality_passing_impostor': 5969} · test {'total': 12000, 'genuine': 6000, 'impostor': 6000, 'quality_passing_genuine': 5980, 'quality_passing_impostor': 5978}. Missing/failed images in test pairs: genuine 20, impostor 22.

ROC summary (test pairs, threshold fitted on test scores; indicative only):

| View | FNMR @ FMR=1e-2 | FNMR @ FMR=1e-3 | FNMR @ FMR=1e-4 |
|---|---:|---:|---:|
| quality-passing only | 6.79% | 10.23% | 12.36% |
| all pairs | 7.10% | 10.27% | 12.65% |

### 4.2 Open-set (quality-passing test probes, gallery = 80% of test identities)

- Gallery identities: 1205 · known probes: 22796 · unknown probes: 2957
- Rank-1: 89.18% · Rank-5: 92.80%
- Unknown-probe false-accept rate at the frozen threshold: 60.53% (1790/2957)
- DIR@FAR (top-1 identity must be correct): dir@far=0.01: 70.54%, dir@far=0.001: 8.89%, dir@far=0.0001: 1.95%

## 5. Decision-level stats (open-set probes through the 1:N policy)

| Outcome | Count | Proportion |
|---|---:|---:|
| match | 18670 | 64.65% |
| no_match | 3351 | 11.60% |
| uncertain | 6805 | 23.57% |
| insufficient_quality | 51 | 0.18% |

Match precision: 98.03% (18302/18670 matches correct). Reason codes: {'below_threshold': 3351, 'clears_threshold_and_margin': 18670, 'close_candidates': 6805, 'low_quality_input': 51}.

## 6. Robustness and fairness slices

### 6.1 Robustness (synthetic degradations on test images)

Robustness uses the test split's images and the same test pair list. `at clean threshold` uses the frozen validation threshold; `slice-calibrated` fits a threshold on the degraded slice itself and is indicative only. Quality rejection counts no-face and insufficient-quality images.

| Slice | Images | Detection failure | Quality rejection | FNMR at clean threshold (95% CI) | FMR at clean threshold | Slice-calibrated FNMR@FMR=1e-3 |
|---|---:|---:|---:|---|---:|---:|

Weak slices flagged (>1.5x clean overall FNMR/FMR or >1.5x clean rejection rate): none.

### 6.2 Fairness (CelebA attribute groups, evaluation only)

Slice rule: pair grouped by image A's attribute label. Overall at threshold: FNMR 10.54%, FMR 0.07%. Pairs are grouped by image A's CelebA attribute label. Labels are coarse (auto/annotator labels), slices are indicative only, and small N gives wide CIs.

| Attribute | Group | Genuine pairs | FNMR | Impostor pairs | FMR | Flag |
|---|---|---:|---:|---:|---:|---|
| 5_o_Clock_Shadow | positive | 548 | 4.56% | 532 | 0.00% | — |
| 5_o_Clock_Shadow | negative | 5432 | 11.14% | 5446 | 0.07% | — |
| Arched_Eyebrows | positive | 1332 | 10.89% | 1444 | 0.00% | — |
| Arched_Eyebrows | negative | 4648 | 10.43% | 4534 | 0.09% | — |
| Attractive | positive | 2854 | 8.23% | 2789 | 0.14% | FMR >1.5x overall |
| Attractive | negative | 3126 | 12.64% | 3189 | 0.00% | — |
| Bags_Under_Eyes | positive | 1128 | 7.45% | 1137 | 0.09% | — |
| Bags_Under_Eyes | negative | 4852 | 11.25% | 4841 | 0.06% | — |
| Bald | positive | 122 | 7.38% | 133 | 0.00% | — |
| Bald | negative | 5858 | 10.60% | 5845 | 0.07% | — |
| Bangs | positive | 868 | 13.25% | 841 | 0.12% | FMR >1.5x overall |
| Bangs | negative | 5112 | 10.07% | 5137 | 0.06% | — |
| Big_Lips | positive | 1222 | 9.74% | 1230 | 0.00% | — |
| Big_Lips | negative | 4758 | 10.74% | 4748 | 0.08% | — |
| Big_Nose | positive | 1404 | 7.83% | 1446 | 0.00% | — |
| Big_Nose | negative | 4576 | 11.36% | 4532 | 0.09% | — |
| Black_Hair | positive | 1402 | 7.56% | 1346 | 0.07% | — |
| Black_Hair | negative | 4578 | 11.45% | 4632 | 0.06% | — |
| Blond_Hair | positive | 852 | 11.74% | 866 | 0.12% | FMR >1.5x overall |
| Blond_Hair | negative | 5128 | 10.34% | 5112 | 0.06% | — |
| Blurry | positive | 407 | 21.87% | 388 | 0.52% | FNMR >1.5x overall, FMR >1.5x overall |
| Blurry | negative | 5573 | 9.71% | 5590 | 0.04% | — |
| Brown_Hair | positive | 1153 | 9.02% | 1150 | 0.00% | — |
| Brown_Hair | negative | 4827 | 10.90% | 4828 | 0.08% | — |
| Bushy_Eyebrows | positive | 742 | 4.45% | 787 | 0.00% | — |
| Bushy_Eyebrows | negative | 5238 | 11.40% | 5191 | 0.08% | — |
| Chubby | positive | 386 | 8.55% | 401 | 0.00% | — |
| Chubby | negative | 5594 | 10.67% | 5577 | 0.07% | — |
| Double_Chin | positive | 304 | 5.59% | 345 | 0.00% | — |
| Double_Chin | negative | 5676 | 10.80% | 5633 | 0.07% | — |
| Eyeglasses | positive | 436 | 14.68% | 470 | 0.00% | — |
| Eyeglasses | negative | 5544 | 10.21% | 5508 | 0.07% | — |
| Goatee | positive | 327 | 4.89% | 346 | 0.00% | — |
| Goatee | negative | 5653 | 10.86% | 5632 | 0.07% | — |
| Gray_Hair | positive | 361 | 9.14% | 319 | 0.00% | — |
| Gray_Hair | negative | 5619 | 10.62% | 5659 | 0.07% | — |
| Heavy_Makeup | positive | 2167 | 9.37% | 2166 | 0.09% | — |
| Heavy_Makeup | negative | 3813 | 11.20% | 3812 | 0.05% | — |
| High_Cheekbones | positive | 2831 | 7.95% | 2794 | 0.07% | — |
| High_Cheekbones | negative | 3149 | 12.86% | 3184 | 0.06% | — |
| Male | positive | 2672 | 8.01% | 2649 | 0.04% | — |
| Male | negative | 3308 | 12.58% | 3329 | 0.09% | — |
| Mouth_Slightly_Open | positive | 3005 | 9.48% | 3023 | 0.10% | — |
| Mouth_Slightly_Open | negative | 2975 | 11.60% | 2955 | 0.03% | — |
| Mustache | positive | 224 | 9.82% | 224 | 0.00% | — |
| Mustache | negative | 5756 | 10.56% | 5754 | 0.07% | — |
| Narrow_Eyes | positive | 633 | 11.37% | 625 | 0.00% | — |
| Narrow_Eyes | negative | 5347 | 10.44% | 5353 | 0.07% | — |
| No_Beard | positive | 5029 | 11.10% | 5069 | 0.08% | — |
| No_Beard | negative | 951 | 7.57% | 909 | 0.00% | — |
| Oval_Face | positive | 1879 | 7.88% | 1887 | 0.11% | FMR >1.5x overall |
| Oval_Face | negative | 4101 | 11.75% | 4091 | 0.05% | — |
| Pale_Skin | positive | 269 | 14.50% | 229 | 0.00% | — |
| Pale_Skin | negative | 5711 | 10.35% | 5749 | 0.07% | — |
| Pointy_Nose | positive | 1490 | 8.66% | 1466 | 0.07% | — |
| Pointy_Nose | negative | 4490 | 11.16% | 4512 | 0.07% | — |
| Receding_Hairline | positive | 465 | 7.31% | 483 | 0.21% | FMR >1.5x overall |
| Receding_Hairline | negative | 5515 | 10.81% | 5495 | 0.05% | — |
| Rosy_Cheeks | positive | 391 | 6.39% | 373 | 0.00% | — |
| Rosy_Cheeks | negative | 5589 | 10.82% | 5605 | 0.07% | — |
| Sideburns | positive | 256 | 7.42% | 251 | 0.00% | — |
| Sideburns | negative | 5724 | 10.67% | 5727 | 0.07% | — |
| Smiling | positive | 3017 | 8.22% | 2979 | 0.10% | FMR >1.5x overall |
| Smiling | negative | 2963 | 12.89% | 2999 | 0.03% | — |
| Straight_Hair | positive | 1192 | 8.56% | 1241 | 0.08% | — |
| Straight_Hair | negative | 4788 | 11.03% | 4737 | 0.06% | — |
| Wavy_Hair | positive | 1752 | 10.67% | 1791 | 0.06% | — |
| Wavy_Hair | negative | 4228 | 10.48% | 4187 | 0.07% | — |
| Wearing_Earrings | positive | 1095 | 10.14% | 1054 | 0.00% | — |
| Wearing_Earrings | negative | 4885 | 10.62% | 4924 | 0.08% | — |
| Wearing_Hat | positive | 343 | 14.29% | 353 | 0.00% | — |
| Wearing_Hat | negative | 5637 | 10.31% | 5625 | 0.07% | — |
| Wearing_Lipstick | positive | 2585 | 10.95% | 2623 | 0.08% | — |
| Wearing_Lipstick | negative | 3395 | 10.22% | 3355 | 0.06% | — |
| Wearing_Necklace | positive | 605 | 12.56% | 637 | 0.00% | — |
| Wearing_Necklace | negative | 5375 | 10.31% | 5341 | 0.07% | — |
| Wearing_Necktie | positive | 499 | 4.21% | 486 | 0.21% | FMR >1.5x overall |
| Wearing_Necktie | negative | 5481 | 11.11% | 5492 | 0.05% | — |
| Young | positive | 4425 | 10.46% | 4440 | 0.05% | — |
| Young | negative | 1555 | 10.74% | 1538 | 0.13% | FMR >1.5x overall |

Flagged weak groups (indicative only, coarse labels, small N): [{'attribute': 'Attractive', 'group': 'positive', 'metric': 'fmr', 'value': 0.001434, 'overall': 0.000669, 'ratio': 2.143, 'n_pairs': 2789, 'low_n': False}, {'attribute': 'Bangs', 'group': 'positive', 'metric': 'fmr', 'value': 0.001189, 'overall': 0.000669, 'ratio': 1.777, 'n_pairs': 841, 'low_n': False}, {'attribute': 'Blond_Hair', 'group': 'positive', 'metric': 'fmr', 'value': 0.001155, 'overall': 0.000669, 'ratio': 1.726, 'n_pairs': 866, 'low_n': False}, {'attribute': 'Blurry', 'group': 'positive', 'metric': 'fnmr', 'value': 0.218673, 'overall': 0.105351, 'ratio': 2.076, 'n_pairs': 407, 'low_n': False}, {'attribute': 'Blurry', 'group': 'positive', 'metric': 'fmr', 'value': 0.005155, 'overall': 0.000669, 'ratio': 7.704, 'n_pairs': 388, 'low_n': False}, {'attribute': 'Oval_Face', 'group': 'positive', 'metric': 'fmr', 'value': 0.00106, 'overall': 0.000669, 'ratio': 1.584, 'n_pairs': 1887, 'low_n': False}, {'attribute': 'Receding_Hairline', 'group': 'positive', 'metric': 'fmr', 'value': 0.00207, 'overall': 0.000669, 'ratio': 3.094, 'n_pairs': 483, 'low_n': False}, {'attribute': 'Smiling', 'group': 'positive', 'metric': 'fmr', 'value': 0.001007, 'overall': 0.000669, 'ratio': 1.505, 'n_pairs': 2979, 'low_n': False}, {'attribute': 'Wearing_Necktie', 'group': 'positive', 'metric': 'fmr', 'value': 0.002058, 'overall': 0.000669, 'ratio': 3.075, 'n_pairs': 486, 'low_n': False}, {'attribute': 'Young', 'group': 'negative', 'metric': 'fmr', 'value': 0.0013, 'overall': 0.000669, 'ratio': 1.943, 'n_pairs': 1538, 'low_n': False}]

## 7. Latency and resources

| Stage | n | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|---:|
| detect | 200 | 6.527 | 9.634 | 11.859 | 7.118 |
| quality | 200 | 0.161 | 0.255 | 0.372 | 0.184 |
| align | 200 | 0.207 | 0.306 | 0.858 | 0.235 |
| embed | 200 | 15.96 | 19.793 | 22.181 | 16.677 |
| total | 200 | 23.521 | 28.181 | 31.088 | 24.214 |

- Peak RSS: main 488.3 MB, child workers 488.3 MB (gate uses the larger).
- Model files on disk: 38.929 MB (FP32 ONNX).
- Clean extraction throughput: 51.228 images/s (3954.881 s for 202599 images; includes disk I/O and CPU contention from 14 workers; capacity estimate excludes tracking/DB/network).

## 8. Error analysis and caveats

- False matches at frozen threshold: 4; false non-matches: 630.
- Top-50 lists are in `error_analysis.json` (pairs only; no images or embeddings). Cause counts across false pairs: {'false_matches': {'no_quality_flag': 4}, 'false_non_matches': {'no_quality_flag': 630}}.

Caveats:

- Pretraining leakage: the baseline embedder (SFace) was pretrained on a large celebrity-web dataset that may overlap with CelebA identities. Our identity-disjoint splits protect only our fine-tuning/calibration splits, not the pretrained model's prior exposure. Treat all CelebA numbers as a development benchmark, possibly optimistic.
- Domain gap: celebrity aligned photos are not CCTV, hostel entrances or drone footage. Never claim transfer from these numbers.
- Annotation limits: CelebA attribute labels are coarse; fairness slices are indicative only.
- No claim of perfect, robust or real-time-at-scale performance is made; only the measured tables above apply, with their stated conditions.
- Aligned/cropped subset: img_align_celeba (178x218 aligned stills) was used, not the unaligned in-the-wild originals (disk limit), so detection is easier than in full scenes.
- LFW sanity benchmark was skipped: the official site was unreachable and LFW has no clear licence/terms. No LFW number is reported.
- Thresholds are fitted on quality-passing validation pairs only and frozen before the single test evaluation. Test FMR may differ from validation FMR due to sampling noise.
- The quality gate is a heuristic and uncalibrated (A-10); its rejection rate affects the quality-passing view and must be reviewed before deployment.
- Robustness slices are synthetic degradations on test images; they are not real camera, CCTV or drone footage.

## 9. Plain-language verdict

On CelebA development data (full dataset; splits: 7152/1518/1507 identities train/val/test), the baseline YuNet + SFace pipeline fails the primary verification gate: FNMR at FMR=1e-3 is 10.23% (target <= 5%). Open-set Rank-1 is 89.18% (target >= 90%). At the frozen validation threshold the test FMR is 0.067% and FNMR is 10.54%. Latency p95 is 28.181 ms (target <= 80 ms). These are development-benchmark numbers on aligned celebrity stills and may be optimistic because the pretrained embedder may have seen overlapping identities. They do not show transfer to CCTV, hostel entrances or drone footage.

Still unproven:

- Real-world transfer to CCTV, hostel entrances, indoor rooms or drone footage.
- LFW sanity benchmark and harder public benchmarks (CALFW, CPLFW, AgeDB-30, CFP-FP).
- Unaligned in-the-wild CelebA originals (only the aligned subset was evaluated).
- Fairness across demographic groups (coarse CelebA attributes only; indicative).
- INT8 quantisation footprint and accuracy drop.
- 30-minute stability soak and sustained live-stream CPU/RAM measurement.
- Stage-2 consented test set and any target-domain pilot data (not collected).
- Liveness / anti-spoof and continuous authentication.
- The extent of pretraining overlap between SFace's training data and CelebA identities.

## NEXT ACTIONS FOR USER

1. Decide whether LFW may be used despite its unclear licence; if yes, download from an approved source and run the 6,000-pair 10-fold sanity protocol.
2. Review the calibrated threshold in calibration.json and name an approver for the D-05 error/latency targets before any operational use.
3. Use docs/CONSENT_TEMPLATE.md for written consent, then collect the Stage-2 consented set (10-30 people, varied lighting/angle/distance/occlusion/device) and run scripts/ingest_consented.py on it.
4. If unaligned in-the-wild CelebA evaluation is needed, free disk space and fetch img_celeba.7z from the official source; rerun this script with the same run procedure.
5. Run the INT8 quantisation experiment on the validation split only after approval and record FNMR delta and model size.
6. Run a 30-minute stability soak and live-stream CPU/RAM measurement on the reference machine.
7. Do not deploy or use on any real person without lawful authority, privacy review and representative testing.
