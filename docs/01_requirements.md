# 01 — Requirements

Traceability: BP = `face_reidentification_vision_blueprint.pdf` section. Priority: M = must, S = should, C = could (for this phase).
No performance numbers are set yet. They are **TBD after baseline**, with a named approver (D-05). Acceptance criteria say how the requirement is verified, not a numeric promise.

## Functional requirements

| ID | Requirement | Priority | Acceptance criteria | BP |
|---|---|---|---|---|
| FR-001 | Each camera or drone publishes observations through one standard observation record | M | Record validates against `schemas/observation.schema.json` | §02, §04 |
| FR-002 | Every observation carries provenance: `source_id`, `observation_id`, `timestamp`, `quality`, `model_version` | M | Schema requires fields; unit test rejects a record missing any of them | §02, §04 |
| FR-003 | Input adapters read image/video from files, camera or drone sources and normalize source metadata | M | File/folder adapter works; camera/drone adapters stubbed behind one interface | §04, §09 |
| FR-004 | Frame sampling and quality gate: detect face, check size, blur, occlusion; output quality metadata and state | M | Low-quality inputs get quality state `low_quality`/`insufficient`; not forced into match | §02, §03, §06 |
| FR-005 | Face normalization: align, crop, scale; no aggressive detail invention | M | Deterministic crop/alignment stage; switches off when detector output is invalid | §02, §06 |
| FR-006 | Embedding service produces versioned feature representations from a swappable model | M | Interface takes normalized face, returns vector + `model_version`; stub returns marked placeholder | §02, §06, §09 |
| FR-007 | Identity gallery stores permitted templates with enrollment, update and deletion; separate stores per path | M | Hostel gallery is not reachable from the Re-ID path; delete removes template | §05, §08, §09 |
| FR-008 | Matching service ranks candidates using a similarity measure and returns top-k with scores | M | Ranked list returned; similarity explicitly not labelled probability | §03, §05 |
| FR-009 | Decision policy returns primary outcome: `match`, `no_match`, `uncertain`, or `insufficient_quality` | M | Pure logic; all four outcomes covered by unit tests | §03, §05 |
| FR-010 | Match requires calibrated threshold **and** margin over second-best candidate | M | Unit test: top score above threshold but margin too small → `uncertain`, not `match` | §05 |
| FR-011 | Decision policy accepts a threshold/calibration config, not hard-coded numbers | M | No numeric thresholds in source; config values flagged uncalibrated until measured | §05 |
| FR-012 | Anomaly service detects cross-observation signals and flags them for human review, separate from the primary outcome | M | Rule-based detectors: cross-source conflict, implausible transition, repeated low-confidence | §03, §05 |
| FR-013 | Anomaly event states "needs review", never "guilty"/"wrongdoing"; ordinary low-quality cases are excluded | M | Event text and docs use review language; low-quality case test yields no anomaly | §03, §05 |
| FR-014 | Audit/event log records minimum necessary event metadata, with access controls and retention limits | M | Log entry links to observation IDs, scores, model version, review status | §03, §09 |
| FR-015 | Dashboard/CLI audit view shows source health, events, confidence, uncertainty, review status | S | Single-stream summary displays these fields | §09, §10 |
| FR-016 | Multi-source support: 5–6 independent source adapters, shared gallery, event correlation, source health | S (later milestone) | 5–6 recorded-file feeds run at once with distinct source IDs | §04, §09 step 04 |
| FR-017 | Drone adapter adds mobile metadata, variable-link handling, stricter quality gating | S (later milestone) | Adapter consumes recorded authorized footage only | §04, §09 step 05 |
| FR-018 | Input adapter supports file/folder, with each source modelled as a file adapter and its own source ID and offset timestamps | M | Two sources with different clock offsets still validate and correlate | D-02, D-07 |
| FR-019 | Every report identifies whether placeholder/stub models were used; such reports are labelled "not evidence" | M | Stub run report contains "not evidence" and placeholder `model_version` | D-03 |
| FR-020 | Hostel verification flow: enroll → verify → decide → audit, with uncertain/failed states and manual fallback | S (design only in Phase 1) | Design document covers all four stages and fallback | §08, §09 step 07 |
| FR-021 | Evaluation harness computes FMR/FNMR from pairs and writes reproducible reports | M | Pair file + config → report file with dataset/config hashes | §07 |
| FR-022 | Human-review workflow: anomaly and uncertain items can be marked reviewed with a reason | S | Review state stored; no automated high-impact action | §03, §05, §08 |

## Non-functional requirements

| ID | Requirement | Priority | Acceptance criteria | BP |
|---|---|---|---|---|
| NFR-001 | Privacy by design: data minimization; raw video not retained by default | M | Config default retains only event metadata/templates; raw frames require explicit opt-in | §03, §08 |
| NFR-002 | Lawful use: lawful basis, informed consent for enrollment, practical non-biometric alternative | M | Documented per data source; no enrollment without consent record | §08 |
| NFR-003 | Security: templates encrypted in transit and at rest; admin access restricted | M | Design/controls documented; applied before any real identity data | §08 |
| NFR-004 | Retention and deletion: explicit retention period per data type, deletion procedure | M | Every store has a retention entry; **periods TO CONFIRM** | §08 |
| NFR-005 | Human oversight: no disciplinary or high-impact decision from a face match alone | M | Decision output is review-assist; hostel access allows manual fallback | §08 |
| NFR-006 | Swappable modules: detector, embedder, matcher, input adapter replaceable without rewriting the app | M | Interfaces are Protocols/ABCs; stub implementations swap via config | §09 |
| NFR-007 | Reproducibility: pinned dependencies, seeded splits, config+data hashes in reports | M | Fresh checkout can run tests and evaluation harness | §07, §09 |
| NFR-008 | Evaluation breadth: FMR, FNMR, ROC/DET, rank-k, latency, RAM, robustness by condition, fairness slices | M (plan); measured later | Evaluation plan defines all; no numbers claimed before measurement | §07 |
| NFR-009 | Fairness & safety: error-rate differences across demographic and capture groups measured before real deployment | M (plan) | Slices defined; any real pilot is gated on results | §07, §08 |
| NFR-010 | Target hardware: CPU-first on one named reference machine; specs recorded with every benchmark | M | Machine name/CPU/RAM/OS written into benchmark report header | D-01 |
| NFR-011 | Latency: frame-to-result, matching time, end-to-end event latency under realistic load | M (measure later) | Targets **TBD after baseline**, set per path; strictest false-accept target for hostel | §07, D-05 |
| NFR-012 | Error targets: per-path FMR/FNMR targets approved by named approver at a review point | M (process) | Open-decision log lists approver + review point once assigned | D-05 |
| NFR-013 | License: each model/dataset passes a license screen before use; CelebA terms checked before use | M | Dataset register and ADR record license status | §01, §06, D-03 |
| NFR-014 | No unmeasured claims: docs/reports do not claim accuracy, "perfect", "works for anyone", "real-time at scale" | M | Report template has a "claims we may not make" check | §07 |
| NFR-015 | No survey-grade identity matching across the two paths: camera/drone path cannot read hostel gallery and vice versa | M | Separate gallery instances/keys; test asserts isolation | §08, D-04 |
| NFR-016 | Portability: Python 3.11+; ONNX Runtime first (PyTorch optional behind same interface) | M | pyproject requires `>=3.11`; runtime is an assumption until benchmarked | D-03 |
| NFR-017 | Audit trail integrity: event log records what produced each decision (scores, threshold version, model version) | M | Report/schemas include versions and scores | §02, §09 |
| NFR-018 | Drone compliance: architecture only; no pursuit/interception/enforcement control outputs | M | No actuation interfaces; docs state constraint | §04 |
| NFR-019 | Source clock handling: timestamps keep original source time plus offset metadata; ingest time separate | M | Schema includes `timestamp`, optional `source_clock_offset_s`, optional `ingested_at` | D-07 |
| NFR-020 | Test data provenance: development vs consented test vs pilot data tagged; "authorized footage" defined in writing | M | Data origin enum in schema; authorization record template | D-02, D-04 |

## Requirement → open decision links

| Decision | Affects |
|---|---|
| D-01 target hardware (CPU-first; named reference machine) | NFR-010, NFR-011 |
| D-02 recorded vs live (recorded; CelebA is stills) | FR-003, FR-018, NFR-020 |
| D-03 detector/embedder selection (license screen gate) | FR-006, NFR-013, NFR-016 |
| D-04 gallery governance (split galleries, TTL store) | FR-007, NFR-001, NFR-004, NFR-015 |
| D-05 latency/error targets (TBD, per path) | NFR-011, NFR-012 |
| D-09 anomaly is a cross-observation detector | FR-012, FR-013 |

See `14_open_decisions_and_assumptions.md` for full entries and D-06/D-07/D-08.
