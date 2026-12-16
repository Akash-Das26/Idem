# 05 — Architecture

Source: BP §02, §03, §04, §09. This is a design target; Phase 2 creates only the skeleton.

## 7-stage pipeline

```mermaid
flowchart LR
    subgraph Sources["Source nodes (5-6 cameras / 5-6 drones)"]
        S1["Camera / drone node<br/>source_id, clock"]
        S2["File adapter<br/>recorded clips, offset clock"]
    end

    S1 --> ING["1. Ingestion adapter<br/>normalize source metadata, sample frames"]
    S2 --> ING
    ING --> GATE["2. Detection & quality gate<br/>detect face, check size/blur/occlusion → quality state"]
    GATE --> NORM["3. Face normalization<br/>align, crop, scale"]
    NORM --> EMB["4. Embedding service<br/>versioned feature vector"]
    EMB --> MATCH["5. Cross-source matching<br/>candidate search, similarity, ranking"]
    MATCH --> DEC["6. Decision & anomaly layer<br/>primary outcome + separate anomaly flag"]
    DEC --> OUT["7. Output & audit<br/>dashboard, event log, human review"]
    GAL[("Identity gallery<br/>permitted templates, separate per path")] --> MATCH
    DEC -. "human review" .-> REVIEW["Reviewer"]
```

**Separate paths:** A (multi-camera) and B (multi-drone) use the shared pipeline. Path C (hostel) reuses validated verification components but has its own enrollment, gallery, store and decision thresholds (`12_hostel_biometric_design.md`). No cross-access.

## Module responsibilities

| Module (package) | Responsibility | Input → Output | Swappable behind | BP |
|---|---|---|---|---|
| `ingestion` | Read image/video from file or stream; attach `source_id`, offset clock; sample frames | Source → raw frame + source metadata | `InputAdapter` | §09 |
| `detection_quality` | Detect face; reject too small/unreliable; compute quality score + state | Frame → face box/crop + quality metadata | `Detector`, `QualityGate` | §02, §03, §06 |
| `embedding` | Normalize face; run selected model; return vector + `model_version` | Face crop → embedding | `Embedder` | §02, §06 |
| `gallery` | Store permitted templates (enroll/update/delete); separate stores per path; recent-observation TTL store | Embedding + ID → stored template | `Gallery` | §05, §08, §09 |
| `matching` | Candidate search, similarity metric, top-k ranking | Embedding + gallery → ranked candidates | `Matcher` | §03, §05 |
| `anomaly` | Rules across observations: conflict, implausible transition, repeated low confidence | Observation/outcome stream → anomaly events | `AnomalyDetector` | §03, §05 |
| `common` | Observation schema, config, versions, pure decision policy | — | — | §02, §04 |
| `dashboard_audit` | Event log, audit trail, review status, source health view | Events → audit records/view | `AuditSink` | §03, §09 |

## Source-node contract (BP §04, §02)

Each node publishes a standard observation record (full spec in `06_observation_schema.md`):

| Field | Required | Notes |
|---|---|---|
| `source_id` | yes | Camera/drone ID |
| `observation_id` | yes | Unique per observation |
| `timestamp` | yes | Capture time, ISO-8601 with timezone |
| `frame_ref` | optional | Frame reference or secure stream pointer (may expire; absent if raw video dropped) |
| `quality` | yes | Quality metadata + state (`usable` / `low_quality` / `insufficient`) |
| `model_version` | yes | Pipeline model set version (stub uses `stub-*`) |
| `location_context` | optional | Permitted zone / approximate position / heading |
| `provenance` | optional | Adapter, stub flag, data origin |

**Rule:** the central system must not depend on vendor-specific camera/drone code. Each source is an adapter behind one interface (BP §04, §09).

## Camera vs drone differences

| Concern | 5–6 cameras | 5–6 drones | Design impact |
|---|---|---|---|
| Viewpoint | Mostly fixed; stable location | Mobile; changing altitude/angle/context | Quality gate stricter for drones; source-aware confidence |
| Metadata | Camera ID, timestamp, zone/coverage | Drone ID, timestamp, approx. position/heading if lawfully available | Same schema; optional `location_context` |
| Conditions | Lighting, occlusion, placement, resolution | Motion blur, distance, vibration, scale/angle change | Quality issues list includes blur/size/pose |
| Connectivity | Stable local network | Variable link; edge buffering, delayed sync | Offset timestamps; out-of-order tolerance; ingestion queue |
| Pipeline | Shared | Same, stricter quality gate | No rewrite; adapter + config only |
| Inference location | Central likely | Node vs central **TO CONFIRM** (D-06) | Embedding interface must allow edge or central |
| Legal | Notice/consent per plan | Aviation/privacy rules; architecture only | No pursuit/interception/enforcement outputs |

## Data stores

| Store | Contents | Path | Retention |
|---|---|---|---|
| Template gallery (hostel) | Encrypted resident templates + minimal record | C only | **TO CONFIRM** |
| Template gallery (Re-ID) | Consented test participants + dev embeddings | A/B only | **TO CONFIRM** |
| Recent-observations store | Short-lived embeddings + provenance for cross-source comparison | A/B | TTL **TO CONFIRM** |
| Event/audit log | Outcome metadata, scores, versions, review status | Shared; role-controlled | **TO CONFIRM** |

## Decision flow (summary; full rules in `07_decision_policy.md`)

1. Quality gate marks `insufficient` / `low_quality` → primary outcome is `insufficient_quality`; not forced into match.
2. Matcher returns ranked candidates with similarity scores.
3. Decision policy (pure, model-independent) returns `match` / `no_match` / `uncertain` using calibrated threshold + margin.
4. Anomaly detector runs separately across observations and raises a review flag; it does not change the primary outcome (D-09).

## Non-goals in architecture

No actuation/control channel for drones. No automatic disciplinary/access consequence from a match alone. No shared gallery between Re-ID and hostel paths.
