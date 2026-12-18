# Run on Cloud (GPU)

**Status:** no GPU job has been run (0 GPU hours used). The CPU baseline was evaluated locally with YuNet + SFace. MobileFaceNet/ArcFace fine-tuning is **not started** because the baseline accuracy gate is not yet measured on real face data (blocked on dataset approval).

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

No notebook is committed because no cloud job is scheduled. Required runtime settings when created: T4 GPU, `requirements-train.txt` (to be added with training deps), persistent checkpoint path, seed fixed, output files listed in the job entry.
