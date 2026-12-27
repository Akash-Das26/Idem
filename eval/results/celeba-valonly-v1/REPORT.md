# Validation-only Phase 3 check (`val-only-v1`)

**Status: validation-only development evidence; test split not evaluated.**
This run was made on 2026-12-27 to check whether a cheap remedy is worth a
held-out test run. It does not change the Stage-1 test result and does not
satisfy the Phase 6 precondition.

## What ran

- Data: the full aligned CelebA identity map (10,177 identities, 202,599
  images). Images were downloaded locally under gitignored `data/celeba/`;
  no images, crops, embeddings or weights are committed.
- Splits: the same seeded identity-disjoint split as `full10177-v1`
  (7,152 / 1,518 / 1,507 train/val/test; split hash
  `19b1b73615571bca0feca1c939ca8ba306f999395b86cb1a004c660d27a8d338`).
- Extraction: `--validation-only` extracted only the 1,518 validation
  identities (30,553 images; 30,497 quality-passing embeddings). Test
  identities were not extracted and test pairs were not created.
- Calibration: validation only; same threshold and margin as `full10177-v1`
  (`threshold 0.377642`, `margin 0.08`, 5,973 genuine / 5,969 impostor
  quality-passing pairs; dataset hash
  `755d873e9832fb4439308296d2f83c95fc75150bc252422f602994e5bd1afd20`).
- Total wall time: 1,091.7 s (extraction 850.4 s with 14 workers).

## Validation-only results

| Check | Target | Measured on validation | Status |
|---|---|---|---|
| FNMR @ FMR=1e-3 (quality-passing) | <= 5% | **9.99%** (ROC; 1e-2: 7.03%, 1e-4: 17.66%) | FAIL |
| Open-set rank-1 (quality-passing) | >= 90% | **89.94%** (23,612 known probes; rank-5 93.35%) | FAIL (by 0.06 pt) |
| Unknown-probe FAR at frozen threshold | warning / report | **55.92%** (2,772 unknown probes) | FLAGGED |
| DIR@FAR=1e-3 | report | 60.70% | REPORTED |
| Latency p95 detect-to-decision | <= 80 ms/face | 44.326 ms (p50 37.053 ms; 199 faces; 2 ORT threads) | PASS |
| Model footprint FP32 | <= 40 MB | 38.929 MB | PASS |
| Peak RAM (probe) | <= 800 MB | 172.59 MB main child probe | PASS |
| Detection failures / quality rejection | report | 0.072% / 0.183% (30,553 validation images) | REPORTED |

Files: `validation_metrics.json`, `calibration.json`, `calibrations.json`.
The validation-only run set `test_split_evaluated: false` and wrote no test
metrics, robustness, fairness or test sanity checks.

## Cheap option probes (not gate evidence)

These quick probes used 250 validation identities (1,171 available images,
742 known probes, 2,000 genuine + 2,000 impostor pairs) to avoid long full
re-extraction runs. They are exploratory only; the full validation-only
baseline above remains the reference.

| Option | FNMR @ FMR=1e-3 | Rank-1 | Note |
|---|---|---|---|
| Baseline: YuNet align + SFace | 9.25% | 93.80% | Reference on probe subset |
| SFace + horizontal-flip embedding average | 8.85% | 94.47% | Small gain; still > 5% |
| GhostFaceNet W1.3 S2 ONNX (align only) | 7.85% | 93.40% | 16.19 MB candidate (gitakoos export of HamadYA weights, SHA256 `ffd8203a0c9e93d90a4957e24d173a883a5a04d64d23c771742c66273518a0db`); not shipped; licence screen incomplete; MS1MV2 training lineage |
| GhostFaceNet + flip average | 8.65% | 93.26% | Flip averaging did not help this model |
| Direct resize without landmark alignment | 78.95% | 37.47% | Alignment is essential; reject |

No tested option reaches the FNMR <= 5% gate. GhostFaceNet was evaluated only
as a local probe and is not added to `models/MODELS.lock`, config defaults or
the pipeline.

## What remains

1. Owner approval and GPU access for the prepared MobileFaceNet + ArcFace
   training script/notebook (`scripts/finetune_mobilefacenet.py`,
   `notebooks/idem_finetune_colab.ipynb`), or approval of another
   licence-screened model change.
2. A full held-out test run only after a candidate passes validation; the
   test split stays untouched until then.
3. Phase 6 (INT8 and 30-minute soak) remains blocked because the accuracy
   gates are not met. LFW remains skipped because its terms are unclear.
4. The Stage-1 full test result remains: FNMR@1e-3 10.23% FAIL; open-set
   rank-1 89.18% FAIL. Do not deploy the baseline.

## Reproduce

```bash
python scripts/run_face_eval.py \
  --images-dir data/celeba/img_align_celeba/img_align_celeba \
  --identities data/celeba/Anno/identity_CelebA.txt \
  --attributes data/celeba/list_attr_celeba.csv \
  --dataset celeba --run-id val-only-v1 \
  --out eval/results/celeba-valonly-v1 \
  --work-dir data/eval/celeba-valonly-v1 \
  --seed 0 --workers 14 --ort-threads 1 --validation-only --bench-sample 200
```
