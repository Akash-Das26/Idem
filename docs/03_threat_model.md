# 03 — Threat Model

Scope: the Re-ID engine (camera/drone), its data stores, and the separate hostel verification path. Based on BP §05, §08, §09. **ASSUMPTION:** a STRIDE-style, asset/actor/risk table is enough for the prototype phase; a formal security review is **TO CONFIRM**.

## Assets

| ID | Asset | Sensitivity |
|---|---|---|
| A-1 | Face templates / embeddings (hostel and Re-ID stores) | High — cannot be reset like a password |
| A-2 | Enrollment records and consent records | High — personal data |
| A-3 | Raw frames / video buffers (if any exist) | High — not retained by default |
| A-4 | Event log, anomaly flags, review notes | Medium–High |
| A-5 | Gallery access credentials and encryption keys | Critical |
| A-6 | Model files and version metadata | Medium — poisoning/integrity risk |
| A-7 | Source nodes (cameras, drones) and their feeds | Medium |
| A-8 | Audit/dashboard outputs | Medium |

## Actors

| Actor | Intent |
|---|---|
| Team developers | Benign; may make mistakes |
| Gallery administrators | Benign; insider risk if access is broad |
| Reviewer | Benign; consumes anomaly/uncertain flags |
| External attacker | Spooffeed, steal templates, tamper logs |
| Unauthorized insider | Misuse gallery, look up someone, alter enrollment |
| Spoofing subject | Present photo, mask, screen or replay to hostel camera or drone feed |
| Source node (compromised/faulty) | Sends false, replayed or mislabeled observations |

## Threats, mitigations, residual risk

| ID | Threat | Vector | Mitigation (design) | Residual risk |
|---|---|---|---|---|
| T-01 | **Spoofing / presentation attack** | Photo, video replay, mask, screen at hostel camera or drone source | Liveness/anti-spoof checks (validated before live use); quality gate; manual fallback; staffed override; spoof-testing plan in `12_hostel_biometric_design.md` | **Open** until spoof tests run; no claim of resistance |
| T-02 | **Template theft** | Data-store breach, backup leak, insider copy | Encrypt templates in transit and at rest; key separation; minimal retention; no raw video by default; access logging | **Open** — encryption/key management TO CONFIRM |
| T-03 | **Misuse of gallery (watchlist drift, snooping)** | Adding non-consented people; using Re-ID store as watchlist; reading hostel gallery from A/B path | Separate stores and keys; consent required for enrollment; short-lived recent-observations store with TTL; roles TO CONFIRM; audit of access | **Open** until roles and audit exist |
| T-04 | **Insider access** | Admin views/edits templates or logs without need | Least-privilege roles; administrative access restricted; two-person rule **TO CONFIRM**; access logs | **Open** |
| T-05 | **False match → wrong action** | Similarity mistaken for probability; close candidates forced to a match; threshold not calibrated | Threshold + margin rule; `uncertain` and `insufficient_quality` outcomes; calibration on representative data; no high-impact decision from a match alone in hostel path | **Open** until calibrated and measured |
| T-06 | **False non-match / lockout** | Quality gate or threshold rejects valid resident | Fallback access; manual review; quality retry flow | Reduced by fallback; UX to validate |
| T-07 | **Observation tampering / replay** | Attacker replays or alters a source observation or its metadata | Provenance fields required in schema; source ID + timestamp + model version; reject out-of-window or malformed observations; HMAC-SHA256 source payload signing with key rotation, timestamp window and replay window (`docs/15_source_signing_and_tls.md`) | **Reduced** — implemented for API observation posts; per-source key binding, shared multi-process replay store and TLS deployment still **TO CONFIRM** |
| T-08 | **Log/audit tampering** | Editing event history to hide use | Append-only log; hash chain **TO CONFIRM**; restricted write access | **Open** |
| T-09 | **Model poisoning / supply-chain** | Untrusted model weights, unsafe serialization | License and source screen (gate); prefer ONNX/safetensors; pinned hashes; no untrusted pickle | **Open** until ADR screening |
| T-10 | **Cross-path data mixing** | Same gallery or key used for Re-ID and hostel | Separate gallery instances/keys; test asserts no cross-read | **Open** until implemented |
| T-11 | **Overbroad retention** | Buffers/logs kept indefinitely | TTL on recent-observation store; retention table per store; deletion job | **Open** — periods TO CONFIRM |
| T-12 | **Demographic error disparity** | Uneven error rates cause unequal denial or flagging | Fairness slices in evaluation plan; pilot gating on slice results | **Open** — unmeasured |
| T-13 | **Drone misuse (pursuit/enforcement)** | Outputs wired to tracking/actuation | Architecture has no actuation interface; outputs are review-only; legal review gate before flight | **Open** — governance, not code |
| T-14 | **Dataset terms breach** | CelebA or test data used beyond license/consent | Dataset register; license screen; data-origin tag in schema; no CelebA in operational gallery | Reduced by process |

## Trust boundaries

1. Source node → ingestion adapter (untrusted input; validate against schema).
2. Ingestion/embedding → gallery/matching (internal).
3. Re-ID path ↔ hostel path (hard isolation boundary).
4. Application → audit log/dashboard (role-controlled read/write).
5. Developer laptop/CI → any real personal data (must not cross; synthetic/consented test data only).

## Review triggers

Re-run this threat model when: a model is selected, live capture is proposed, a drone flies, hostel pilot starts, roles change, or store/retention design changes. Owner: **TO CONFIRM**.
