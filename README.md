# Idem

Idem: a modular multi-view face re-identification engine. It receives face observations from multiple cameras or drones, compares observations across sources with confidence-aware decisions, and flags inconsistencies for human review. A separate consent-based hostel access-verification path reuses validated components (design only in this phase).

**Source of truth:** [`face_reidentification_vision_blueprint.pdf`](face_reidentification_vision_blueprint.pdf)
**Status:** S1–S6 implementation complete; local tests, benchmark and synthetic anomaly scenario pass. Real-face accuracy evaluation is blocked on dataset license/approval. No accuracy on real face data has been measured. See [`docs/PROGRESS.md`](docs/PROGRESS.md) and [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md).

## Current scope

- Planning documents in [`docs/`](docs/). Start with [`docs/00_project_charter.md`](docs/00_project_charter.md), the open-decision log [`docs/14_open_decisions_and_assumptions.md`](docs/14_open_decisions_and_assumptions.md) and the implementation decisions [`docs/decisions.md`](docs/decisions.md).
- Standard observation record: [`schemas/observation.schema.json`](schemas/observation.schema.json) (doc: `docs/06_observation_schema.md`, schema version `0.1.1`).
- Decision policies: `docs/07_decision_policy.md` (1:N re-identification) and `docs/07a_verification_policy_1to1.md` (1:1 hostel verification, design only).
- Working CPU pipeline: YuNet + SFace via ONNX Runtime, quality gate, 5-point alignment, IoU tracking, cosine matching, anomaly rules AN-01..AN-05, SQLite encrypted templates, hash-chained audit log, FastAPI, Streamlit dashboard.
- Baselines and licenses: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), `models/MODELS.lock`.
- API reference: [`docs/API.md`](docs/API.md). Security and privacy: [`docs/SECURITY.md`](docs/SECURITY.md), [`docs/PRIVACY_AND_RETENTION.md`](docs/PRIVACY_AND_RETENTION.md).
- Evaluation tooling under `eval/` and `scripts/`; results in `eval/results/`.

## Repo layout

```
docs/                       Planning, design, security, model cards, progress, final report
configs/                    default.yaml, sources.yaml, zones.yaml, model_versions.yaml
models/MODELS.lock          Pinned model URL/SHA256/license (weights are gitignored)
schemas/observation.schema.json
scripts/                    fetch_models.py, check_docs.py, make_splits.py, run_eval.py,
                            run_scenarios.py, bench.py
src/idem/
  common/                   Config, errors, time, logging, observation model, decision policy
  ingestion/                File/folder, video, recorded-drone, synthetic adapters
  detection_quality/        Detector interface, YuNet, stub, quality gate
  alignment/                5-point similarity alignment to 112x112
  embedding/                Embedder interface, SFace, stub
  gallery/                  Identity templates and recent-observation TTL store
  matching/                 Cosine similarity and ranking
  decision/                 Calibrated policy loader and uncalibrated wrapper
  anomaly/                  Rules AN-01..AN-05, source health monitor
  pipeline/                 Orchestration, IoU tracker, enrollment, CLI, factory
  storage/                  SQLite repo, encrypted templates, audit hash chain, retention
  api/                      FastAPI app with role tokens
  telemetry/                Stage timers, percentiles, RSS
  evaluation/               Splits, pairs, metrics, calibration, degradations, scenarios
dashboard/app.py            Streamlit audit dashboard
eval/                       Evaluation docs and results
tests/                      Unit, contract, property, integration, failure, security tests
```

## Quick start

```bash
# Python 3.11+; default runtime is ONNX Runtime CPU-first
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
python scripts/fetch_models.py          # download pinned models and verify SHA256
make check                              # ruff + mypy + pytest + docs check
make demo                               # stub demo, labelled "not evidence"
make demo-multi                         # 6 simulated sources with stub models
make bench                              # CPU benchmark (writes eval/results/bench/bench.json)
```

Real models on approved local media:

```bash
python -m idem.pipeline.cli demo --source <clip_or_image_folder> --backend onnx \
  --gallery <folder_with_one_subfolder_per_identity> --consent \
  --calibration <calibration.json> --profile camera
```

Without a calibration file, thresholds stay null and the system returns `uncertain` with reason `uncalibrated`; it never emits `match`.

## Model downloads and licensing

`scripts/fetch_models.py` downloads only entries in `models/MODELS.lock` and verifies SHA256. Baseline models are YuNet 2023mar and SFace 2021dec from OpenCV Zoo (Apache-2.0); see `docs/MODEL_CARD.md`. Model files are gitignored. No dataset is downloaded; CelebA terms are unverified and require the owner's approval (see `docs/DATASET_TERMS.md`).

## Dependency pins

- **Single source of truth:** `pyproject.toml` declares broad version ranges; `requirements.txt` and `requirements-dev.txt` hold the exact pins for direct dependencies. Change the range and the pin together in the same commit.
- Keep the `ruff` pin in `requirements-dev.txt` equal to the `ruff-pre-commit` `rev` in `.pre-commit-config.yaml`.
- Pins are checked on Python 3.11, 3.12 and 3.13 in CI.
- `numpy` is pinned to `2.4.6` because `numpy` 2.5.x requires Python >= 3.12.
- `jsonschema[format-nongpl]` is pinned so that date-time format checking runs.

## Constraints (non-negotiable)

- Every observation keeps provenance: `source_id`, `observation_id`, `timestamp`, `quality`, `model_version`, `provenance`.
- `uncertain` and `insufficient_quality` are valid outputs. Never force a binary match.
- Similarity is not a probability. A 1:N match needs a calibrated threshold **and** a margin over the second-best candidate. The 1:1 hostel path is threshold-only (`docs/07a_verification_policy_1to1.md`).
- Anomaly is a separate cross-observation detector for human review, never proof of wrongdoing and never a fourth primary outcome.
- CelebA is for pipeline development only, subject to its license/terms. It is never a resident or operational identity gallery.
- Hostel biometrics is a separate application: consent, non-biometric fallback, encrypted templates, retention limits, no raw video by default, no high-impact decision from a face match alone.
- Drone work is vision architecture only: no pursuit, interception or enforcement.
- Stub outputs are marked `stub-*` and reports using them say "not evidence".

## License

See [`LICENSE`](LICENSE).
