# 00 — Project Charter

**Working title:** Idem — multi-view face re-identification engine
**Source of truth:** `face_reidentification_vision_blueprint.pdf` (v1, Dec 2026)

## Purpose

Build one modular identity-matching engine. It receives face observations from multiple independent visual sources and decides whether those observations likely show the same person. It manages confidence, uncertainty and inconsistency, and exposes results in an auditable interface. This is not a single-camera face-recognition demo (BP §01, §03).

## Re-ID vs recognition (scope driver)

- **Re-identification (core):** "Do these separate observations appear to show the same person?" Cross-source matching.
- **Recognition / verification (related, separate):** "Which enrolled person is this?" Used only in the hostel path.
- Do not mix the two galleries. (BP §01, §08; D-04)

## The three application paths

| Path | Goal | Notes |
|---|---|---|
| **A — Multi-camera** | Match the same identity across 5–6 fixed camera streams | Different viewpoint, lighting, quality. BP §01, §04 |
| **B — Multi-drone** | Extend the same pipeline to 5–6 mobile drone source nodes | Each drone is a source node, not a separate recognizer. Vision architecture only: no pursuit, interception or enforcement. BP §01, §04 |
| **C — Hostel biometric** | Separate consent-based access verification at a hostel entrance | Different purpose, enrollment, threat model, legal basis and UX. BP §08 |
| **Shared foundation** | Observation schema, quality gate, embedding, matching, decision policy, audit, dashboard | Reused; modules must be swappable. BP §04, §09 |

## Scope

**In scope (this phase)**
- Planning documents, open-decision log, observation schema.
- Repo skeleton and a single-stream MVP skeleton (Phase 3, after review).
- Evaluation plan and model-selection process. No model has been selected or validated yet.

**Out of scope**
- Any claim of accuracy, speed or fitness. Nothing is measured yet (BP §07, §10).
- Autonomous pursuit, interception or enforcement by drones (BP §04).
- Using CelebA or any celebrity data as a resident or operational identity gallery (BP §01, §08).
- Live deployment, real surveillance or a live hostel pilot before legal/privacy review, security testing, consented enrollment and a manual fallback exist (BP §09 step 07).
- Training or downloading datasets/models without team approval (session rule).

**Non-negotiable constraints** (from the blueprint)
1. Every observation carries provenance: source, observation ID, timestamp, quality metadata, model version (BP §02, §04).
2. "Uncertain" and "insufficient quality" are valid outputs. Never force a binary match (BP §03).
3. Similarity is not probability. Thresholds are calibrated on representative data (BP §05).
4. Match = clears calibrated threshold **and** has margin over the second-best candidate (BP §05).
5. Anomaly is a signal for human review, never proof of wrongdoing (BP §03, §05).
6. CelebA is for pipeline development only, subject to its license/terms (BP §01, §06).
7. Hostel path: consented enrollment, non-biometric alternative, encrypted templates, retention limits, no raw video by default, no high-impact decision from a face match alone (BP §08).
8. Modules are swappable: detector, embedding model, matcher, input adapter (BP §09).

## Team definition of done

From BP §10. Each item needs an owner and evidence file when met.

| # | Deliverable | Evidence |
|---|---|---|
| 1 | End-to-end single-stream pipeline with documented setup and repeatable inference | README + run log |
| 2 | Model card with source, license, inputs, limitations, version | Completed `11_model_card_template.md` instance |
| 3 | Held-out evaluation: false-match and false-non-match behaviour | Evaluation report from `09_evaluation_plan.md` |
| 4 | Multi-source demo with 5–6 simulated or authorized feeds | Demo config + source adapters |
| 5 | Drone-source adapter on recorded/controlled authorized footage before any live operation | Adapter + authorization record |
| 6 | Anomaly examples: true conflicts and ordinary low-quality cases handled correctly | Anomaly test cases |
| 7 | Dashboard showing confidence, uncertainty, source, timestamp, review status | Screenshot/spec |
| 8 | Resource benchmarks on actual target hardware | Benchmark report with machine specs |
| 9 | Security, privacy, retention, consent, human-review documentation | Docs 02, 03, 04, 12 |
| 10 | Separate, explicitly scoped hostel verification design with fallback access | `12_hostel_biometric_design.md` |

## Governance

- Roles (enroll/view/update/delete, data authorization, target approval): **TO CONFIRM** (see `14_open_decisions_and_assumptions.md`).
- Every document marks unknown facts as **ASSUMPTION** or **TO CONFIRM**.
