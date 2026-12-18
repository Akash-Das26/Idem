# Evaluation

Tooling for the evaluation plan in `docs/09_evaluation_plan.md`.

- `scripts/make_splits.py` — seeded identity-disjoint splits and pairs from an embeddings `.npz`.
- `scripts/run_eval.py` — calibration on validation, verification/open-set metrics on test.
- `scripts/run_scenarios.py` — synthetic multi-source anomaly scenario with ground truth.
- `scripts/bench.py` — latency, matching time, RSS and throughput on this machine.

No CelebA or other real-person data is downloaded by this repository. Stage-1
CelebA evaluation is blocked until the license screen and data access are
approved by the project owner. `--synthetic-demo` exercises the harness with
random embeddings and is labelled **not evidence**.

Results are written under `eval/results/<name>/` with `run.json` and `metrics.json`.
