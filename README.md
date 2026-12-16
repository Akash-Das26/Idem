# Idem

Idem: a modular multi-view face re-identification engine. It receives face observations from multiple cameras or drones, compares observations across sources with confidence-aware decisions, and flags inconsistencies for human review. A separate consent-based hostel access-verification path reuses validated components.

**Source of truth:** [`face_reidentification_vision_blueprint.pdf`](face_reidentification_vision_blueprint.pdf)
**Status:** Phase 1 + Phase 2 complete (planning docs + repo skeleton). No model is selected. No accuracy or performance has been measured.

## Current scope

- Planning documents in [`docs/`](docs/). Start with [`docs/00_project_charter.md`](docs/00_project_charter.md) and the open-decision log [`docs/14_open_decisions_and_assumptions.md`](docs/14_open_decisions_and_assumptions.md).
- Standard observation record: [`schemas/observation.schema.json`](schemas/observation.schema.json) (doc: `docs/06_observation_schema.md`, schema version `0.1.1`).
- Decision policies: `docs/07_decision_policy.md` (1:N re-identification) and `docs/07a_verification_policy_1to1.md` (1:1 hostel verification).
- Package skeleton under `src/idem/`. Pipeline logic arrives in Phase 3.

## Repo layout

```
docs/                       Planning and design documents (00-14, plus 07a)
schemas/observation.schema.json
scripts/check_docs.py       Docs consistency checker
src/idem/
  common/                   Schemas, config, pure decision policy
  ingestion/                Input adapters (file/folder, camera, drone)
  detection_quality/        Face detection and quality gate
  embedding/                Normalization + embedding service
  gallery/                  Identity templates and recent-observation store
  matching/                 Candidate search, similarity, ranking
  anomaly/                  Cross-observation anomaly rules
  dashboard_audit/          Event log, audit, review status
tests/                      pytest tests
.github/workflows/ci.yml    CI stub
```

## Quick start

```bash
# ASSUMPTION: Python 3.11+; default runtime target is ONNX Runtime (CPU-first)
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
pre-commit install
make check
```

Or with `make`:

```bash
make install-dev   # install pinned deps + pre-commit hooks
make check         # ruff check + pytest
```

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
- No downloaded models or datasets and no training without team approval. Stub outputs are marked `stub-*` and reports using them say "not evidence".

## License

See [`LICENSE`](LICENSE).
