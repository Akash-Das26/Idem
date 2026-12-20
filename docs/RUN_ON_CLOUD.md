# Run on Cloud (CPU verification and GPU fine-tune)

**Status (2026-12-20):** 0 GPU hours used. A clean-clone verification run completed on a free Colab **CPU** runtime on 2026-12-19 (`notebooks/idem_colab_eval.ipynb`). The Stage-1 baseline was evaluated locally on 2026-12-19/20 on the full 10,177-identity CelebA aligned dataset (`eval/results/celeba-full10177-v1/REPORT.md`): it **fails two accuracy gates** (FNMR 10.23% at FMR=1e-3 vs <= 5%; open-set rank-1 89.18% vs >= 90%) while passing latency, RAM, footprint and throughput targets. The fine-tune remedy is ready as a resumable script and Colab notebook but is **BLOCKED_ON_USER** on owner approval and GPU access; it has not been run.

## Current evaluation and remedy status

- Stage-1 local evaluation completed on the full aligned `img_align_celeba` set (10,177 identities, 202,599 images; splits 7,152/1,518/1,507 train/val/test; `--skip-robustness`). Details and caveats: `eval/results/celeba-full10177-v1/REPORT.md`. The subset archive `eval/results/celeba-subset2000-v1/REPORT.md` holds the 8 robustness slices.
- Gate misses: verification FNMR@FMR=1e-3 = 10.23% (95% CI 8.96–11.39%) and open-set rank-1 = 89.18%; unknown-probe FAR 60.53%; test quality rejection 0.17%; LFW sanity skipped (terms unclear).
- Remedy order from the evaluation instructions: (1) check quality/alignment for bugs — done, parity and determinism checks passed; (2) test per-profile calibration / detector settings; (3) consider SCRFD; (4) fine-tune MobileFaceNet + ArcFace on GPU; (5) INT8 only after a pass. Steps 2–3 were not run; step 4 is scripted and blocked.
- Unaligned in-the-wild originals were not run (disk/data limit); full-run robustness slices were skipped. LFW and consented-set evaluation were not run.

## Fine-tune job (resumable, BLOCKED_ON_USER)

Script: `scripts/finetune_mobilefacenet.py` · notebook: `notebooks/idem_finetune_colab.ipynb` · training dependencies: `requirements-train.txt` (torch, onnx; not installed in the local runtime or CI).

Do **not** run until the owner approves GPU training on the licensed CelebA data (`docs/DATASET_TERMS.md`: non-commercial research only, no redistribution) and a GPU runtime is available. No fine-tuned weights exist.

What the job does:

1. Reads an identity-disjoint split file from `eval/splits/` (full example: `eval/splits/celeba_full10177-v1.splits.json`; subset archive example: `eval/splits/celeba_subset2000-v1.splits.json`).
2. Aligns train/val/test images to 112×112 with YuNet + the repo 5-point alignment and caches JPEG crops under gitignored data/finetune/aligned/; existing crops are skipped so a restarted session resumes.
3. Trains a 128-d L2-normalized MobileFaceNet-style embedder with ArcFace loss (scale 64, margin 0.5). Input contract matches the existing SFace embedder: RGB float32 0..255, NCHW 112×112 (the model divides by 255 internally). Drop it in only as a new `model_version` after ONNX parity passes.
4. Saves `last.pt` and `best.pt` atomically every 100 steps and at each epoch (model, head, optimizer, scheduler, epoch, step, best validation FNMR, RNG state). `--resume` continues; `--max-hours 2` stops at a step boundary and leaves a resumable checkpoint for free Colab/Kaggle session limits.
5. Early stopping uses validation FNMR at FMR=1e-3 only; the test split is used once after training.
6. Exports `model.onnx` (opset 13, dynamic batch), `embeddings_val.npz`, `embeddings_test.npz` (so later calibration needs no GPU) and train_summary.json with ONNX-vs-torch parity.

Cloud command (after approval; see the notebook for Colab):

```bash
python scripts/finetune_mobilefacenet.py \
  --splits eval/splits/celeba_full10177-v1.splits.json \
  --images-dir data/celeba/img_align_celeba/img_align_celeba \
  --identities data/celeba/Anno/identity_CelebA.txt \
  --checkpoint-dir /content/drive/MyDrive/idem_finetune/checkpoints \
  --out-dir data/finetune/out \
  --epochs 20 --batch-size 64 --workers 4 --resume --max-hours 2
```

Persistent-path and artifact rules:

- Keep checkpoints on Google Drive or Kaggle persistent output; cache/output paths inside the repo must stay under gitignored `data/` or `artifacts/`.
- No secrets in the notebook or files. Kaggle credentials come from the environment; image identity labels come from the approved copy with the MD5 verified in `docs/DATASET_TERMS.md`.
- Do not commit images, crops, checkpoints, embeddings or weights. After a run, record the ONNX checksum, metrics, model card and ADR; evaluate the exported test embeddings with `scripts/run_eval.py` against the frozen split. If the gate passes, run INT8 and check FNMR delta <= 1 pt and size <= 15 MB. Stop after 3 logged attempts without a pass.
- `--allow-cpu` is only for a tiny smoke test; the job refuses to train on CPU by default because local CPU/time budget was not approved for training.

## BLOCKED_ON_USER checklist

| Item | Action |
|---|---|
| Dataset approval and owner sign-off | Confirm the CelebA terms in `docs/DATASET_TERMS.md` and sign off on local evaluation and any GPU fine-tune; decide whether to attempt LFW/consented data |
| LFW decision | Decide whether to use LFW given the unclear terms and unreachable official site (currently skipped, D-27) |
| Unaligned run | Full aligned 10,177-identity split is done; decide whether to obtain unaligned in-the-wild originals |
| Fine-tune GPU job | Approve GPU training on Colab/Kaggle T4; run `notebooks/idem_finetune_colab.ipynb` (or the command above) and return `model.onnx`, embeddings and metrics |
| Calibration review | Review full-run validation-fitted threshold 0.377642 and margin 0.08; name an approver (D-05); decide on per-profile calibration next |
| Open-set threshold/margin | Review unknown-probe FAR 60.53% at the verification threshold and 23.57% uncertain decisions before any candidate-search use |
| INT8 quantization | Only after a gate pass; measure FNMR delta <= 1% and size <= 15 MB |
| 30-minute soak | Run once Stage-1 data/model decisions settle |

## Colab CPU verification run (2026-12-19)

Notebook: `notebooks/idem_colab_eval.ipynb`. Recorded output: `eval/results/colab/bench.json`. Repo commit at run: `32cb3b9`.

**Runtime:** Colab CPU, Intel Xeon @ 2.20 GHz, 2 vCPU, 12.67 GB RAM, Linux x86_64, Python 3.13.18, ONNX Runtime 1.32.0, YuNet + SFace ONNX, 20 timed runs after warm-up.

| Step | Result |
|---|---|
| Install from clean clone | PASS |
| `scripts/fetch_models.py` | PASS: both SHA256 hashes verified |
| `ruff check`, `ruff format --check`, `mypy`, `scripts/check_docs.py` | PASS |
| `pytest` | PASS: exit 0; 122 tests passed at that run (now 155) |
| `make demo`, `make demo-multi` | PASS: stub outputs labelled not evidence |
| `scripts/run_scenarios.py` | PASS: 5/5 injected anomalies matched, recall 1.0, 0 false alerts |
| `scripts/run_eval.py --synthetic-demo` | PASS: FMR/FNMR 0.0, rank-1/5 1.0 (not evidence) |

**Efficiency on the 2-vCPU Colab runtime:**

| Measurement | Value | Target | Result |
|---|---:|---|---|
| YuNet detect p50 / p95 | 21.425 / 43.881 ms | — | stage metric |
| SFace embed p50 / p95 | 39.832 / 45.445 ms | — | stage metric |
| Detect to decision p95 | 89.326 ms | <= 80 ms per face | **MISSED on 2 vCPU** |
| Matching @ 1,000 templates p50 / p95 | 0.021 / 0.028 ms | — | scale check |
| Matching @ 10,000 templates p50 / p95 | 0.228 / 0.637 ms | <= 5 ms | PASS |
| Estimated capacity | 11.19 faces/s | 24 faces/s for 6 sources @ 4 fps | **MISSED on 2 vCPU** |
| Process RSS | 231.86 MB | < 800 MB budget | PASS |
| Model footprint (FP32) | 38.93 MB | <= 40 MB | PASS |

**Reading:** clean install and functional checks pass on Colab CPU. The latency and throughput targets need more CPU cores than the free 2-vCPU runtime provides; the recorded target-machine benchmark (Ryzen 7 8840HS, 16 logical cores) stays the reference for CPU gates. A Kaggle CPU run can use the same commands; no Kaggle run was made. GPU fine-tuning requires a T4 runtime, `requirements-train.txt`, persistent checkpoint storage, a fixed seed and the outputs listed above.
