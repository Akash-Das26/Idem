# 08 — Anomaly Rules (Initial, Rule-Based)

**Traceability:** BP §03, §05, §09 (step 06); decision D-09.
An anomaly is a signal for **human review**, never proof of wrongdoing. The anomaly layer runs across observations and never changes a primary outcome (`07_decision_policy.md`). All thresholds here are placeholders: values are **TO CONFIRM** after measurement.

## 1. What counts as an anomaly (initial detectors)

| ID | Rule | Signal | Minimum inputs | Placeholder parameters |
|---|---|---|---|---|
| AN-01 | **Cross-source conflict** | Same identity (or overlapping confident track) reported at two sources at the same time, where one person cannot be at both places (one person, two places) | Two or more `match` outcomes to the same identity from different `source_id`s; source zone/location; timestamps | Time window `W_conflict` (TO CONFIRM); same-zone vs different-zone rule (TO CONFIRM) |
| AN-02 | **Implausible identity transition** | One identity appears at source A then source B inside an impossible travel time | Consecutive `match` events + source locations + `min_travel_time(sourceA, sourceB)` | Travel-time table/tolerance (TO CONFIRM) |
| AN-03 | **Repeated low-confidence** | The same source/identity (or source overall) keeps producing uncertain or near-threshold results in a window | Sequence of `uncertain` outcomes (or low-quality matches) for same `source_id` | Count `N_repeat` and window `W_repeat` (TO CONFIRM) |
| AN-04 | **Source inconsistency** (from BP §03) | A source's observations disagree with its peers or its own metadata (e.g., clock jump, impossible frame rate) | Source health metrics + timestamps | Drift/frame-rate limits (TO CONFIRM) |
| AN-05 | **Duplicate/conflicting observation review** (from BP §02, §03) | Duplicate observation IDs or conflicting quality/model metadata for one ID | Observation records | — |

**ASSUMPTION:** AN-01..AN-03 are the MVP set. AN-04/AN-05 are added in the multi-source stage.

## 2. What is NOT an anomaly (ordinary low-quality cases)

These must be excluded before any anomaly rule runs. A single poor frame is not suspicious (BP §05: "account for ordinary capture failures before escalating").

| Condition | Handling |
|---|---|
| `quality.state == "insufficient"` | Outcome `insufficient_quality`; wait for a better frame. No anomaly |
| `quality.state == "low_quality"` with issues like `blurry`, `occluded`, `too_small`, `extreme_pose`, `low_light` | Normal quality event; retry request. Not an anomaly |
| `uncertain` outcome from close candidates at one source, once | Normal uncertainty. Only repeats inside `W_repeat` can raise AN-03 |
| Source offline / dropped stream / reconnect | Source-health event, not a person anomaly |
| Face not detected | No observation produced; not an anomaly |
| Stub-model output (`model_version` starts with `stub-`) | Never raises an anomaly; marked **"not evidence"** |

## 3. Exclusion gate (order matters)

1. Drop stub or placeholder outcomes.
2. Drop observations with `quality.state` in {`insufficient`} or with ordinary quality issues (unless the issue persists repeatedly in AN-03 window).
3. Exclude isolated `uncertain` outcomes from AN-01/AN-02; retain counts for AN-03.
4. Group exact duplicates for AN-01/AN-02, but preserve duplicate observation IDs and conflicting-ID cases as evidence for AN-05 (do not silently hide them).
5. Apply AN-01..AN-03.
6. Attach anomaly event to evidence: observation IDs, `source_id`s, timestamps, scores, model versions, rule ID, parameters used.
7. Set `review_status = "pending"`. No automated consequence.

## 4. Anomaly event shape (planned)

| Field | Description |
|---|---|
| `event_id` | Unique |
| `rule_id` | AN-01…AN-05 |
| `created_at` | Time created |
| `observation_ids`, `source_ids`, `identity_ids` | Evidence links |
| `scores`, `threshold_used`, `calibration_id`, `model_version` | Reproducible evidence |
| `explanation` | Plain-language reason, e.g., "same identity matched at camera-02 and camera-05 within 4 s" |
| `review_status` | `pending` / `reviewed_no_action` / `reviewed_escalated` (labels **TO CONFIRM**) |
| `reviewer`, `review_note` | Filled by human |
| `is_anomaly_proof` | Always false — documentation note that anomaly ≠ wrongdoing |

## 5. Explainability and fairness notes

- Every anomaly shows the observations and scores that caused it (BP §05).
- Anomaly volume must be reported by source and by demographic/capture slice in evaluation; avoid rules that systematically flag one group or one low-quality camera (BP §07).
- Do not tune anomaly thresholds on the test split.
- A clean `match` can coexist with an anomaly (e.g., same identity at two places at once) — D-09.

## 6. Test cases (planned for Phase 3/later)

| ID | Scenario | Expected |
|---|---|---|
| AT-01 | Two `match` outcomes, same identity, different sources, 4 s apart | AN-01 event, pending review |
| AT-02 | Same as AT-01 but one observation `insufficient` quality | No anomaly |
| AT-03 | Same as AT-01 but stub pipeline | No anomaly; report "not evidence" |
| AT-04 | Identity at A then B inside impossible travel time | AN-02 event |
| AT-05 | Identity at A then B after plausible travel time | No anomaly |
| AT-06 | 1 `uncertain` outcome | No anomaly |
| AT-07 | N `uncertain` outcomes for same source in window | AN-03 event |
| AT-08 | Stream drops and reconnects | Source-health event only |
| AT-09 | Duplicate observation ID (same ID, same or conflicting metadata) | Deduped for AN-01/AN-02; retained as evidence for AN-05 (not hidden) |
| AT-10 | Anomaly event + primary `match` | Primary outcome unchanged; event pending review |
