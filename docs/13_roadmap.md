# 13 — Roadmap

**Traceability:** BP §09 (build sequence), §10 (definition of done). Owners are **TBD** (TO CONFIRM).
No dates or durations are promised. A milestone closes when its exit criteria are met.

| # | Milestone | Blueprint step | Deliverables | Owner | Exit criteria |
|---|---|---|---|---|---|
| M1 | **Foundation** | 01 | Docs 00–14, observation schema, repo skeleton, open-decision log | TBD | Phase 1+2 reviewed; schema validates; decisions D-01..D-10 logged; legal/privacy review owner named |
| M2 | **Single-stream MVP** | 02 | Module interfaces; observation record; pure decision policy + unit tests (TC-01..TC-15); file/folder adapter; stub detector/embedder; evaluation harness skeleton | TBD | Tests pass; pipeline runs on one recorded file with stubs; reports labelled "not evidence"; no downloads/training without approval |
| M3 | **Evaluation loop** | 03 | Seeded identity-disjoint splits; benchmark protocol executed on candidates (after license screen); first real reports with FMR/FNMR/ROC/DET, rank-k, latency, RAM, robustness slices; ADR decision; model card | TBD | ADR accepted; model(s) chosen on measured data; calibration_id recorded; target approver named (D-05) |
| M4 | **Multi-camera** | 04 | 5–6 independent source adapters (recorded files with source IDs + offset timestamps); shared gallery; recent-observation TTL store; event correlation; source health | TBD | 5–6 simulated authorized sources run together; clock offsets validated (D-07); path isolation test passes |
| M5 | **Drone adapter** | 05 | Mobile metadata; variable-link/out-of-order handling; stricter quality gating; source-aware confidence; controlled recorded-footage demo | TBD | Adapter works on authorized recorded footage; legal review for drone footage done; no live flight required for exit |
| M6 | **Anomaly layer** | 06 | Rule detectors AN-01..AN-03 (then AN-04/05); exclusion gate; explainable events; human-review workflow; dashboard/audit view | TBD | Anomaly test cases AT-01..AT-10 pass; review status exposed; no automated consequence |
| M7 | **Hostel pilot (separate)** | 07 | Separate enroll/verify/decide/audit flow; encrypted store with own key; fallback access; spoof-testing results; pilot gating checklist complete | TBD | All six gating criteria in `12_hostel_biometric_design.md` §6 met and signed off |

## Sequencing rules

- Do not start M4 before M3 has a measured baseline and an ADR decision.
- Do not start M5 live flight at any milestone; M5 is recorded/controlled footage only.
- M6 may proceed in parallel with M4/M5 once the decision policy and observation schema are stable.
- M7 starts only after legal/privacy review and security testing; it reuses validated components but keeps its own gallery, store, thresholds, and fallback.
- Any dataset/model download or training needs explicit team approval (session rule).

## Immediate next steps after Phase 2 review

1. Review docs + skeleton; confirm open decisions or leave as defaults.
2. Start M2 (Phase 3): interfaces, observation model, decision policy, file adapter, stub detector/embedder, evaluation harness.
3. Assign owner for legal/privacy review (J-02) and sponsor/approver names (D-10).
4. Run license screen for candidate detector/embedder and CelebA terms.

## Milestone status tracker

Status as of 2026-12-20. `docs/PROGRESS.md` is the source of truth.

| Milestone | Status |
|---|---|
| M1 Foundation | Done — docs 00–14, observation schema 0.1.1, configs, CI, pinned models (`models/MODELS.lock`), model card |
| M2 Single-stream MVP | Done — CPU pipeline with YuNet + SFace, stub models, CLI demo; uncalibrated thresholds return `uncertain` |
| M3 Evaluation loop | Done with gate misses — full CelebA aligned run `full10177-v1`: FNMR@FMR=1e-3 10.23% (target <= 5%) and open-set rank-1 89.18% (target >= 90%) FAIL; no model approved for deployment |
| M4 Multi-camera | Done (prototype) — 6 source specs, shared gallery, IoU tracking, source health; cross-source linking off (`matching.cross_source.t_link` is null) |
| M5 Drone adapter | Done for recorded footage only — no live flight; controlled authorised footage test not done |
| M6 Anomaly layer | Done (synthetic scenario only) — AN-01..AN-05, review queue, API role tokens with HMAC source signing, encrypted storage, audit chain; live CPU measured on synthetic clips, short soak smoke passed, 30-minute full-model soak and TLS proxy validation not run |
| M7 Hostel pilot | Design only (`docs/12_hostel_biometric_design.md`); not implemented; needs legal/privacy review |
