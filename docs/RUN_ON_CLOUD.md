# Run on Cloud (CPU verification and GPU training)

**Status:** 0 GPU hours used. A clean-clone verification run completed on a free Colab **CPU** runtime on 2026-12-19 (`notebooks/idem_colab_eval.ipynb`). GPU training is **not started** because the baseline accuracy gate is not yet measured on real face data (blocked on dataset approval). The CPU baseline was evaluated locally with YuNet + SFace.

## Why no cloud run yet

- The baseline fails no measured gate because no real-face accuracy measurement exists yet. Stage-1 evaluation requires the approved CelebA embeddings export (`docs/DATASET_TERMS.md`, `docs/PROGRESS.md`).
- The CPU benchmark meets the latency, matching, model-footprint and memory targets on the target machine (`docs/FINAL_REPORT.md`).

## When a cloud run becomes needed

Run a free GPU notebook (Colab or Kaggle, T4 16 GB) only if the measured CPU baseline misses the accuracy gate:

1. Use the approved split file from `eval/splits/` (identity-disjoint).
2. Fine-tune MobileFaceNet with ArcFace loss on aligned 112×112 training crops; early stop on validation FNMR at FMR=1e-3 (see `docs/09_evaluation_plan.md`).
3. Checkpoint every N steps and at epoch end to persistent storage; support resume; keep jobs <= 2 h; no secrets in the notebook.
4. Export ONNX with a pinned opset; verify parity (max cosine difference < 1e-4); save validation/test embeddings as `.npz` so calibration never needs a GPU again.
5. Return artifacts (ONNX + embeddings `.npz` + metrics JSON) to `artifacts/` (gitignored), verify checksums, and record model card + ADR (`docs/10_model_selection_adr.md`).

## BLOCKED_ON_USER checklist

| Item | Action |
|---|---|
| Dataset approval | Complete license screen in `docs/DATASET_TERMS.md`; approve or reject CelebA/consented data |
| Stage-1 local eval | Provide approved embeddings `.npz`; run `python scripts/run_eval.py --npz <file>.npz --out eval/results/celeba --model-version sface-2021dec@0ba9fbfa --dataset celeba` |
| Calibration review | Inspect the generated calibration.json in the evaluation output folder; decide on target FMR/margin and named approver (D-05) |
| Fine-tune decision | Only if FNMR at FMR=1e-3 misses the gate; then run the GPU job above |
| INT8 quantization | After baseline pass; measure FNMR delta <= 1% and size <= 15 MB |

## Colab CPU verification run (2026-12-19)

Notebook: `notebooks/idem_colab_eval.ipynb`. Recorded output: `eval/results/colab/bench.json`. Repo commit at run: `32cb3b9`.

**Runtime:** Colab CPU, Intel Xeon @ 2.20 GHz, 2 vCPU, 12.67 GB RAM, Linux x86_64, Python 3.13.18, ONNX Runtime 1.32.0, YuNet + SFace ONNX, 20 timed runs after warm-up.

| Step | Result |
|---|---|
| Install from clean clone | PASS |
| `scripts/fetch_models.py` | PASS: both SHA256 hashes verified |
| `ruff check`, `ruff format --check`, `mypy`, `scripts/check_docs.py` | PASS |
| `pytest` | PASS: exit 0; 122 tests pass in the clean-clone local run |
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

**Reading:** clean install and functional checks pass on Colab CPU. The latency and throughput targets need more CPU cores than the free 2-vCPU runtime provides; the recorded target-machine benchmark (Ryzen 7 8840HS, 16 logical cores) stays the reference for CPU gates. Both runs are measured; neither uses real face accuracy evidence.

A Kaggle CPU or GPU run can use the same commands or notebook cells. No Kaggle run was made. GPU training, if needed later, requires: T4 GPU, `requirements-train.txt` (to be added with training deps), persistent checkpoint path, fixed seed and listed output files.
