# 10 — Model Selection ADR (Template + Benchmark Protocol)

**Traceability:** BP §06, §07, §09; D-01, D-03, D-08.
**No winner is selected in this document.** Candidate names below are slots to fill; nothing is benchmarked yet. Do not write fabricated numbers.

## Part A — ADR template

```
# ADR-00X: <Decision title>

- Status: proposed | accepted | rejected | superseded
- Date:
- Deciders: <names/roles — TO CONFIRM>
- Related: 01_requirements.md, 04_dataset_register.md, 09_evaluation_plan.md

## Context
<What need forces a decision? Module, path, constraints.>

## Candidates
| Candidate | Source/version | License | Input size | Runtime | Notes |
|---|---|---|---|---|---|

## License screen (gate — must pass before benchmark results are used)
| Candidate | License | Commercial/educational use | Redistribution | Model weights terms | Verdict (pass/fail/needs review) | Reviewer |
|---|---|---|---|---|---|---|

## Benchmark protocol used
<Link to run bundle(s) under 09_evaluation_plan.md.>

## Measured results
| Metric | Cand A | Cand B | ... | Machine |
|---|---|---|---|---|
| FMR @ threshold | | | | reference machine |
| FNMR @ threshold | | | | |
| ROC/DET summary | | | | |
| Rank-1 / Rank-5 | | | | |
| Latency (median/tail) | | | | |
| Peak RAM / model size | | | | |
| Robustness (worst slice) | | | | |
| Fairness slices | | | | |
| License verdict | | | | |

## Decision
<Chosen candidate or "no decision yet" + reason.>

## Consequences
<Swappability impact, fallback candidate, re-evaluation triggers.>

## Not measured / open items
```

## Part B — Benchmark protocol

**Step 0 — License screen (gate).** Before any accuracy benchmark: record license text/version, allowed uses, redistribution limits, weight terms, attribution duties. A candidate that fails the screen is not benchmarked. (D-03)

**Step 1 — Fix the baseline.**
- Reference machine named, specs recorded (D-01): CPU model, cores, RAM, OS, runtime version, optional GPU.
- Fixed dataset split + hashes; validation for calibration, test untouched until final report.
- Fixed preprocessing (image size, normalization) per candidate as documented by its authors.
- Fixed quality gate; use same inputs for every candidate.

**Step 2 — Detector candidates.** Compare on: detection rate on usable faces, false detections, small/blurred face behaviour, speed, memory, license. Record per-condition slice (size, blur, pose, occlusion).

**Step 3 — Embedding candidates.** Compare on: FMR/FNMR at matched operating points (same FMR for comparison), ROC/DET, rank-1/rank-5 retrieval, similarity-margin distributions (for decision policy), robustness slices, latency, RAM, model size, input size, license.

**Step 4 — Efficiency tests (only after baseline correctness).** Quantization, smaller input sizes, batching, hardware acceleration. Report separately; do not mix with baseline numbers.

**Step 5 — Decision.** Fill the ADR. Choose based on measured accuracy, speed, memory, license and deployment constraints (BP §06). If no candidate passes gates, record "no decision yet" and keep the stub interface.

**Step 6 — Re-evaluation triggers.** New model version, new domain stage, changed hardware, changed quality gate, or calibration drift.

## Candidate shortlist (slots, not endorsements)

| Slot | Candidate name | Source/version | Runtime | License status | Notes |
|---|---|---|---|---|---|
| Detector | TBD | TBD | ONNX Runtime preferred (**ASSUMPTION**) | TO CONFIRM | Evaluate at least 2 |
| Embedder | TBD | TBD | ONNX Runtime (PyTorch optional behind same interface) | TO CONFIRM | Evaluate at least 2 careful: many public face models have non-commercial research licenses; check before use |

**ASSUMPTION:** ONNX Runtime is the default inference target for the CPU-first prototype; PyTorch is allowed behind the same interface if a candidate needs it. Confirm after benchmark.

**Rule:** no downloads or training without team approval. Stub models carry `model_version = "stub-0.0.0"` and produce "not evidence" reports.
