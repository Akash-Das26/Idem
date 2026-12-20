# Evaluation Report — celeba

Run ID: `subset2000-v1` · Date: 2026-12-20T04:29:07.576100+00:00 · Evidence label: **measured run (development benchmark, possibly optimistic)**

> **Verdict:** Does not meet all gates on development data: Verification FNMR @ FMR=1e-3 (quality-passing test pairs, ROC threshold).

## 1. Run metadata

| Item | Value |
|---|---|
| Git commit | `63e2f51457a0b842e99c56b16095b5dc1d1f7b5f` |
| Config hash | `dba393b3ad02887f78b363aac6c85c9448c24709cd1b95a3f00ea7441f3fbd1d` |
| Dataset | celeba |
| Images processed | 39632 |
| Identities | 2000 |
| Subset | subset of 2000/10177 identities (seed 99); not the full CelebA benchmark; splits: 1379/282/339 identities train/val/test |
| Model versions | {'detector': 'yunet-2023mar@8f2383e4', 'embedder': 'sface-2021dec@0ba9fbfa', 'quality_gate': 'quality-0.1.0', 'normalizer': 'align-112@0.1.0'} |
| Split hash (seed 0) | `297189269d9510dca3d8759749074b9adbf9429c789b910852da9cc1896bd21e` |
| Pair file hashes | val `1797a47016238cae932a90717ebb7be8df9bdeacdc8aa5cf1093ae51bac77740` · test `3d35c24050a0f1a0bfe18279a3085cefac8d1b490ede444c04dfcc5d1403c02b` |
| Hardware | AMD Ryzen 7 8840HS w/ Radeon 780M Graphics (16 logical), 30.63 GB RAM, Python 3.12.3 |
| Extraction | 862.185 s, 10 workers, ORT threads/worker 1 |
| Threshold | calibrated on validation only at FMR=0.001; calibration_id `thr-20261220-2f51fb0d` |
| Calibration margin | 0.1 (max validation uncertain rate 0.2) |

## 2. Gate table

| Gate | Target | Measured | Status |
|---|---|---|---|
| Verification FNMR @ FMR=1e-3 (quality-passing test pairs, ROC threshold) | <= 5% | 13.76% (95% CI conditional on threshold [11.30%, 16.38%]) | **FAIL** |
| Verification FNMR @ FMR=1e-2 and 1e-4 (quality-passing, ROC) | report both | 1e-2: 9.29% · 1e-4: 18.02% | **REPORTED** |
| Frozen validation threshold operating point (test) | FMR near 1e-3, report FMR and FNMR | threshold 0.3717; test FMR 0.134% [0.050%, 0.234%]; test FNMR 13.00% [10.448%, 15.619%] | **REPORTED** |
| Open-set Rank-1 (quality-passing probes) | >= 90% | 91.65% (4985 known probes) | **PASS** |
| Latency p95 detect-to-decision (CPU, single process) | <= 80 ms/face | 24.052 ms (p50 21.185 ms; 200 faces, 2 ORT threads) | **PASS** |
| Model footprint FP32 | <= 40 MB | 38.929 MB | **PASS** |
| Peak RAM (single process probe) | <= 800 MB | 283.91 MB (main 283.91 MB) | **PASS** |
| Throughput estimate (single process, 24 faces/s target) | >= 24 faces/s | 46.10 faces/s (excludes tracking/DB/network) | **PASS** |
| INT8 footprint/accuracy | <= 15 MB; FNMR drop <= 1 pt | not produced (needs separate quantisation run) | **NOT STARTED** |
| Robustness slices | per-slice report; weak slices flagged | 8 slices; weak: gaussian_blur, brightness_contrast, downscale_0.5, occlusion, rotate_10, motion_blur, perspective | **REPORTED** |
| Fairness slices | per-attribute report; >1.5x overall flagged | 40 attributes; flagged groups: 15 | **REPORTED** |
| Sanity checks (Section 5) | all applicable checks pass | 7 passed, 0 failed, 1 skipped (LFW terms unclear) | **PASS** |
| Calibration uses validation only; test opened once | fit on val only | thresholds fitted on 5987 genuine / 5986 impostor val pairs | **PASS** |

## 3. Detection and quality-gate stats

| Split | Images | Faces found | No face / decode error | Detection failure rate | Insufficient quality | Low quality | Usable | Quality-passing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 39632 | 39613 | 19 | 0.05% | 0.12% | 0.01% | 99.82% | 99.84% |
| train | 27440 | 27425 | 15 | 0.05% | 0.12% | 0.00% | 99.82% | 99.82% |
| val | 5625 | 5625 | 0 | 0.00% | 0.11% | 0.02% | 99.88% | 99.89% |
| test | 6567 | 6563 | 4 | 0.06% | 0.09% | 0.05% | 99.80% | 99.85% |

Detection failures (no face found or decode error) are kept in the pair lists. In the **all pairs** view they count as non-match / insufficient quality; the **quality-passing** view keeps only pairs where both images passed the quality gate.

## 4. Verification and open-set results

### 4.1 Verification (identity-disjoint test pairs, thresholds fitted on validation)

| Target FMR | Val threshold | View | Genuine pairs | Impostor pairs | FNMR (95% CI) | FMR (95% CI) |
|---|---:|---|---:|---:|---|---|
| 1e-2 | 0.303074 | all pairs (failures count as fail) | 6000 | 6000 | 9.57% [7.30%, 11.94%] | 0.95% [0.71%, 1.20%] |
| 1e-2 | 0.303074 | quality-passing only | 5983 | 5980 | 9.31% [7.03%, 11.70%] | 0.95% [0.71%, 1.20%] |
| 1e-3 | 0.371719 | all pairs (failures count as fail) | 6000 | 6000 | 13.25% [10.67%, 15.90%] | 0.13% [0.05%, 0.23%] |
| 1e-3 | 0.371719 | quality-passing only | 5983 | 5980 | 13.00% [10.45%, 15.62%] | 0.13% [0.05%, 0.23%] |
| 1e-4 | 0.416023 | all pairs (failures count as fail) | 6000 | 6000 | 16.35% [13.70%, 19.01%] | 0.03% [0.00%, 0.08%] |
| 1e-4 | 0.416023 | quality-passing only | 5983 | 5980 | 16.11% [13.53%, 18.81%] | 0.03% [0.00%, 0.08%] |

Pair counts: val {'total': 12000, 'genuine': 6000, 'impostor': 6000, 'quality_passing_genuine': 5987, 'quality_passing_impostor': 5986} · test {'total': 12000, 'genuine': 6000, 'impostor': 6000, 'quality_passing_genuine': 5983, 'quality_passing_impostor': 5980}. Missing/failed images in test pairs: genuine 17, impostor 20.

ROC summary (test pairs, threshold fitted on test scores; indicative only):

| View | FNMR @ FMR=1e-2 | FNMR @ FMR=1e-3 | FNMR @ FMR=1e-4 |
|---|---:|---:|---:|
| quality-passing only | 9.29% | 13.76% | 18.02% |
| all pairs | 9.55% | 13.50% | 18.25% |

### 4.2 Open-set (quality-passing test probes, gallery = 80% of test identities)

- Gallery identities: 271 · known probes: 4985 · unknown probes: 638
- Rank-1: 91.65% · Rank-5: 94.80%
- Unknown-probe false-accept rate at the frozen threshold: 26.96% (172/638)
- DIR@FAR (top-1 identity must be correct): dir@far=0.01: 82.05%, dir@far=0.001: 79.18%, dir@far=0.0001: 79.18%

## 5. Decision-level stats (open-set probes through the 1:N policy)

| Outcome | Count | Proportion |
|---|---:|---:|
| match | 4157 | 66.03% |
| no_match | 1345 | 21.36% |
| uncertain | 784 | 12.45% |
| insufficient_quality | 10 | 0.16% |

Match precision: 99.09% (4119/4157 matches correct). Reason codes: {'below_threshold': 1345, 'clears_threshold_and_margin': 4157, 'close_candidates': 784, 'low_quality_input': 10}.

## 6. Robustness and fairness slices

### 6.1 Robustness (synthetic degradations on test images)

Robustness uses the test split's images and the same test pair list. `at clean threshold` uses the frozen validation threshold; `slice-calibrated` fits a threshold on the degraded slice itself and is indicative only. Quality rejection counts no-face and insufficient-quality images.

| Slice | Images | Detection failure | Quality rejection | FNMR at clean threshold (95% CI) | FMR at clean threshold | Slice-calibrated FNMR@FMR=1e-3 |
|---|---:|---:|---:|---|---:|---:|
| gaussian_blur | 6567 | 0.14% | 8.16% | 28.45% [25.50%, 31.54%] | 0.20% | 16.33% |
| brightness_contrast | 6567 | 0.29% | 0.40% | 14.80% [12.22%, 17.49%] | 0.17% | 15.17% |
| downscale_0.5 | 6567 | 0.08% | 0.78% | 15.22% [12.65%, 17.82%] | 0.22% | 16.25% |
| occlusion | 6567 | 1.14% | 2.54% | 29.08% [26.11%, 32.17%] | 0.18% | 31.77% |
| jpeg_q25 | 6567 | 0.11% | 0.18% | 15.97% [13.41%, 18.50%] | 0.13% | 17.29% |
| rotate_10 | 6567 | 0.11% | 0.26% | 13.33% [10.83%, 15.87%] | 0.15% | 13.77% |
| motion_blur | 6567 | 0.32% | 1.63% | 19.47% [16.82%, 22.07%] | 1.65% | 34.48% |
| perspective | 6567 | 0.08% | 0.24% | 12.60% [10.07%, 15.09%] | 0.18% | 13.15% |

Weak slices flagged (>1.5x clean overall FNMR/FMR or >1.5x clean rejection rate): gaussian_blur, brightness_contrast, downscale_0.5, occlusion, rotate_10, motion_blur, perspective.

### 6.2 Fairness (CelebA attribute groups, evaluation only)

Slice rule: pair grouped by image A's attribute label. Overall at threshold: FNMR 13.00%, FMR 0.13%. Pairs are grouped by image A's CelebA attribute label. Labels are coarse (auto/annotator labels), slices are indicative only, and small N gives wide CIs.

| Attribute | Group | Genuine pairs | FNMR | Impostor pairs | FMR | Flag |
|---|---|---:|---:|---:|---:|---|
| 5_o_Clock_Shadow | positive | 480 | 8.33% | 501 | 0.20% | — |
| 5_o_Clock_Shadow | negative | 5503 | 13.41% | 5479 | 0.13% | — |
| Arched_Eyebrows | positive | 1489 | 13.83% | 1445 | 0.28% | FMR >1.5x overall |
| Arched_Eyebrows | negative | 4494 | 12.73% | 4535 | 0.09% | — |
| Attractive | positive | 2724 | 10.13% | 2761 | 0.22% | FMR >1.5x overall |
| Attractive | negative | 3259 | 15.40% | 3219 | 0.06% | — |
| Bags_Under_Eyes | positive | 1224 | 9.40% | 1206 | 0.08% | — |
| Bags_Under_Eyes | negative | 4759 | 13.93% | 4774 | 0.15% | — |
| Bald | positive | 154 | 16.23% | 140 | 0.00% | — |
| Bald | negative | 5829 | 12.92% | 5840 | 0.14% | — |
| Bangs | positive | 821 | 17.30% | 826 | 0.12% | — |
| Bangs | negative | 5162 | 12.32% | 5154 | 0.14% | — |
| Big_Lips | positive | 1209 | 12.99% | 1231 | 0.08% | — |
| Big_Lips | negative | 4774 | 13.01% | 4749 | 0.15% | — |
| Big_Nose | positive | 1469 | 9.39% | 1483 | 0.00% | — |
| Big_Nose | negative | 4514 | 14.18% | 4497 | 0.18% | — |
| Black_Hair | positive | 1257 | 12.01% | 1263 | 0.16% | — |
| Black_Hair | negative | 4726 | 13.27% | 4717 | 0.13% | — |
| Blond_Hair | positive | 889 | 11.14% | 840 | 0.24% | FMR >1.5x overall |
| Blond_Hair | negative | 5094 | 13.33% | 5140 | 0.12% | — |
| Blurry | positive | 443 | 20.54% | 464 | 0.43% | FNMR >1.5x overall, FMR >1.5x overall |
| Blurry | negative | 5540 | 12.40% | 5516 | 0.11% | — |
| Brown_Hair | positive | 1061 | 11.69% | 1092 | 0.09% | — |
| Brown_Hair | negative | 4922 | 13.29% | 4888 | 0.14% | — |
| Bushy_Eyebrows | positive | 726 | 7.02% | 801 | 0.25% | FMR >1.5x overall |
| Bushy_Eyebrows | negative | 5257 | 13.83% | 5179 | 0.12% | — |
| Chubby | positive | 454 | 6.61% | 499 | 0.00% | — |
| Chubby | negative | 5529 | 13.53% | 5481 | 0.15% | — |
| Double_Chin | positive | 421 | 9.26% | 417 | 0.00% | — |
| Double_Chin | negative | 5562 | 13.29% | 5563 | 0.14% | — |
| Eyeglasses | positive | 448 | 16.07% | 463 | 0.00% | — |
| Eyeglasses | negative | 5535 | 12.76% | 5517 | 0.15% | — |
| Goatee | positive | 361 | 14.40% | 349 | 0.00% | — |
| Goatee | negative | 5622 | 12.91% | 5631 | 0.14% | — |
| Gray_Hair | positive | 375 | 7.20% | 367 | 0.00% | — |
| Gray_Hair | negative | 5608 | 13.39% | 5613 | 0.14% | — |
| Heavy_Makeup | positive | 2152 | 12.17% | 2147 | 0.14% | — |
| Heavy_Makeup | negative | 3831 | 13.47% | 3833 | 0.13% | — |
| High_Cheekbones | positive | 2811 | 9.36% | 2789 | 0.14% | — |
| High_Cheekbones | negative | 3172 | 16.24% | 3191 | 0.13% | — |
| Male | positive | 2653 | 10.33% | 2634 | 0.15% | — |
| Male | negative | 3330 | 15.14% | 3346 | 0.12% | — |
| Mouth_Slightly_Open | positive | 2953 | 12.70% | 2920 | 0.14% | — |
| Mouth_Slightly_Open | negative | 3030 | 13.30% | 3060 | 0.13% | — |
| Mustache | positive | 276 | 6.52% | 267 | 0.00% | — |
| Mustache | negative | 5707 | 13.32% | 5713 | 0.14% | — |
| Narrow_Eyes | positive | 689 | 11.32% | 644 | 0.00% | — |
| Narrow_Eyes | negative | 5294 | 13.22% | 5336 | 0.15% | — |
| No_Beard | positive | 5108 | 13.27% | 5083 | 0.14% | — |
| No_Beard | negative | 875 | 11.43% | 897 | 0.11% | — |
| Oval_Face | positive | 1934 | 8.32% | 1899 | 0.21% | FMR >1.5x overall |
| Oval_Face | negative | 4049 | 15.24% | 4081 | 0.10% | — |
| Pale_Skin | positive | 279 | 23.30% | 275 | 0.00% | FNMR >1.5x overall |
| Pale_Skin | negative | 5704 | 12.50% | 5705 | 0.14% | — |
| Pointy_Nose | positive | 1394 | 10.33% | 1347 | 0.22% | FMR >1.5x overall |
| Pointy_Nose | negative | 4589 | 13.82% | 4633 | 0.11% | — |
| Receding_Hairline | positive | 637 | 9.42% | 656 | 0.00% | — |
| Receding_Hairline | negative | 5346 | 13.43% | 5324 | 0.15% | — |
| Rosy_Cheeks | positive | 323 | 13.00% | 322 | 0.31% | FMR >1.5x overall |
| Rosy_Cheeks | negative | 5660 | 13.00% | 5658 | 0.12% | — |
| Sideburns | positive | 280 | 9.64% | 289 | 0.00% | — |
| Sideburns | negative | 5703 | 13.17% | 5691 | 0.14% | — |
| Smiling | positive | 3086 | 10.24% | 3062 | 0.13% | — |
| Smiling | negative | 2897 | 15.95% | 2918 | 0.14% | — |
| Straight_Hair | positive | 1199 | 9.76% | 1119 | 0.27% | FMR >1.5x overall |
| Straight_Hair | negative | 4784 | 13.82% | 4861 | 0.10% | — |
| Wavy_Hair | positive | 1794 | 13.60% | 1836 | 0.16% | — |
| Wavy_Hair | negative | 4189 | 12.75% | 4144 | 0.12% | — |
| Wearing_Earrings | positive | 1072 | 12.69% | 1051 | 0.29% | FMR >1.5x overall |
| Wearing_Earrings | negative | 4911 | 13.07% | 4929 | 0.10% | — |
| Wearing_Hat | positive | 327 | 25.69% | 306 | 0.00% | FNMR >1.5x overall |
| Wearing_Hat | negative | 5656 | 12.27% | 5674 | 0.14% | — |
| Wearing_Lipstick | positive | 2620 | 13.78% | 2569 | 0.16% | — |
| Wearing_Lipstick | negative | 3363 | 12.40% | 3411 | 0.12% | — |
| Wearing_Necklace | positive | 646 | 11.92% | 616 | 0.32% | FMR >1.5x overall |
| Wearing_Necklace | negative | 5337 | 13.13% | 5364 | 0.11% | — |
| Wearing_Necktie | positive | 446 | 4.71% | 473 | 0.21% | FMR >1.5x overall |
| Wearing_Necktie | negative | 5537 | 13.67% | 5507 | 0.13% | — |
| Young | positive | 4473 | 13.12% | 4471 | 0.18% | — |
| Young | negative | 1510 | 12.65% | 1509 | 0.00% | — |

Flagged weak groups (indicative only, coarse labels, small N): [{'attribute': 'Arched_Eyebrows', 'group': 'positive', 'metric': 'fmr', 'value': 0.002768, 'overall': 0.001338, 'ratio': 2.069, 'n_pairs': 1445, 'low_n': False}, {'attribute': 'Attractive', 'group': 'positive', 'metric': 'fmr', 'value': 0.002173, 'overall': 0.001338, 'ratio': 1.624, 'n_pairs': 2761, 'low_n': False}, {'attribute': 'Blond_Hair', 'group': 'positive', 'metric': 'fmr', 'value': 0.002381, 'overall': 0.001338, 'ratio': 1.78, 'n_pairs': 840, 'low_n': False}, {'attribute': 'Blurry', 'group': 'positive', 'metric': 'fnmr', 'value': 0.205418, 'overall': 0.130035, 'ratio': 1.58, 'n_pairs': 443, 'low_n': False}, {'attribute': 'Blurry', 'group': 'positive', 'metric': 'fmr', 'value': 0.00431, 'overall': 0.001338, 'ratio': 3.222, 'n_pairs': 464, 'low_n': False}, {'attribute': 'Bushy_Eyebrows', 'group': 'positive', 'metric': 'fmr', 'value': 0.002497, 'overall': 0.001338, 'ratio': 1.866, 'n_pairs': 801, 'low_n': False}, {'attribute': 'Oval_Face', 'group': 'positive', 'metric': 'fmr', 'value': 0.002106, 'overall': 0.001338, 'ratio': 1.575, 'n_pairs': 1899, 'low_n': False}, {'attribute': 'Pale_Skin', 'group': 'positive', 'metric': 'fnmr', 'value': 0.232975, 'overall': 0.130035, 'ratio': 1.792, 'n_pairs': 279, 'low_n': False}, {'attribute': 'Pointy_Nose', 'group': 'positive', 'metric': 'fmr', 'value': 0.002227, 'overall': 0.001338, 'ratio': 1.665, 'n_pairs': 1347, 'low_n': False}, {'attribute': 'Rosy_Cheeks', 'group': 'positive', 'metric': 'fmr', 'value': 0.003106, 'overall': 0.001338, 'ratio': 2.321, 'n_pairs': 322, 'low_n': False}, {'attribute': 'Straight_Hair', 'group': 'positive', 'metric': 'fmr', 'value': 0.002681, 'overall': 0.001338, 'ratio': 2.004, 'n_pairs': 1119, 'low_n': False}, {'attribute': 'Wearing_Earrings', 'group': 'positive', 'metric': 'fmr', 'value': 0.002854, 'overall': 0.001338, 'ratio': 2.134, 'n_pairs': 1051, 'low_n': False}, {'attribute': 'Wearing_Hat', 'group': 'positive', 'metric': 'fnmr', 'value': 0.256881, 'overall': 0.130035, 'ratio': 1.975, 'n_pairs': 327, 'low_n': False}, {'attribute': 'Wearing_Necklace', 'group': 'positive', 'metric': 'fmr', 'value': 0.003247, 'overall': 0.001338, 'ratio': 2.427, 'n_pairs': 616, 'low_n': False}, {'attribute': 'Wearing_Necktie', 'group': 'positive', 'metric': 'fmr', 'value': 0.002114, 'overall': 0.001338, 'ratio': 1.58, 'n_pairs': 473, 'low_n': False}]

## 7. Latency and resources

| Stage | n | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |
|---|---:|---:|---:|---:|---:|
| detect | 200 | 6.022 | 7.637 | 9.133 | 6.331 |
| quality | 200 | 0.138 | 0.174 | 0.226 | 0.145 |
| align | 200 | 0.178 | 0.214 | 0.297 | 0.185 |
| embed | 200 | 14.739 | 17.121 | 17.622 | 15.029 |
| total | 200 | 21.185 | 24.052 | 25.594 | 21.69 |

- Peak RSS: main 283.91 MB, child workers 0.0 MB (gate uses the larger).
- Model files on disk: 38.929 MB (FP32 ONNX).
- Clean extraction throughput: 45.967 images/s (862.185 s for 39632 images; includes disk I/O and CPU contention from 10 workers; capacity estimate excludes tracking/DB/network).

## 8. Error analysis and caveats

- False matches at frozen threshold: 8; false non-matches: 778.
- Top-50 lists are in `error_analysis.json` (pairs only; no images or embeddings). Cause counts across false pairs: {'false_matches': {'no_quality_flag': 8}, 'false_non_matches': {'no_quality_flag': 775, 'low_quality': 3}}.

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

On CelebA development data (subset of 2000/10177 identities (seed 99); not the full CelebA benchmark; splits: 1379/282/339 identities train/val/test), the baseline YuNet + SFace pipeline fails the primary verification gate: FNMR at FMR=1e-3 is 13.76% (target <= 5%). Open-set Rank-1 is 91.65% (target >= 90%). At the frozen validation threshold the test FMR is 0.134% and FNMR is 13.00%. Latency p95 is 24.052 ms (target <= 80 ms). These are development-benchmark numbers on aligned celebrity stills and may be optimistic because the pretrained embedder may have seen overlapping identities. They do not show transfer to CCTV, hostel entrances or drone footage.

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
