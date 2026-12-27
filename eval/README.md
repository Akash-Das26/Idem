# Evaluation

Tooling for the evaluation plan in `docs/09_evaluation_plan.md` and the
EVALUATION RUN INSTRUCTIONS (sections 1–9).

- `scripts/run_face_eval.py` — full Stage-1 image run: detect → quality gate →
  align → embed → identity-disjoint splits/pairs → calibration on validation →
  test verification/open-set/decision metrics → robustness and fairness slices →
  sanity checks → `metrics.json`, `run.json`, `REPORT.md`, SVG plots and
  `error_analysis.json` under eval/results/<run_id>/. Raw/extracted arrays stay
  under gitignored data/eval/<run_id>/.
  `--validation-only` fits and reports validation metrics only: it extracts only
  validation identities when an identity file is given, does not create test
  pairs, does not compute test metrics, robustness, fairness or test sanity
  checks, and writes `validation_metrics.json` with `test_split_evaluated:
  false`. `--config PATH` selects an alternate config YAML.
- `scripts/make_splits.py` — seeded identity-disjoint splits and pairs from an
  embeddings `.npz` (legacy embeddings-only path).
- `scripts/run_eval.py` — calibration and verification/open-set metrics from an
  embeddings `.npz`, or the synthetic self-test (`--synthetic-demo`).
- `scripts/run_scenarios.py` — synthetic multi-source anomaly scenario with ground truth.
- `scripts/bench.py` — latency, matching time, RSS and throughput on this machine.
- `scripts/ingest_consented.py` — validate a consent manifest, encrypt consented
  images at rest with `IDEM_CONSENT_KEY`, and write identity-disjoint lists
  (`docs/CONSENT_TEMPLATE.md`).
- `scripts/delete_consented.py` — delete a person's / consent's encrypted files,
  remove index and list entries, and append a deletion record.

Rules:
- Before downloading any dataset, record source URL, licence/terms and date in
  `docs/DATASET_TERMS.md` (`http://` and `https://` links are not checked by
  `scripts/check_docs.py`).
- Datasets and images live only under gitignored data/. Do not commit images,
  embeddings, raw model inputs or face crops.
- `--synthetic-demo` exercises the harness with random embeddings and is labelled
  **not evidence**.
- Reports from real data carry the caveats from the evaluation instructions:
  possible pretraining overlap, domain gap, coarse attribute labels, and no
  claim of perfect/robust/real-time-at-scale performance.
