# 12 — Hostel Biometric Design (Separate Application)

**Traceability:** BP §08, §09 (step 07), §10. **Status:** design only; not approved for live use. No legal conclusions here — see `02_lawful_use_privacy_plan.md` and legal review.

## 1. Why separate from Re-ID

The hostel path reuses validated face-verification components, but has its own purpose, enrollment, gallery, threat model, UX, legal basis and thresholds. It is not the camera/drone system with a different camera (BP §08).

| Aspect | Camera/drone Re-ID (A/B) | Hostel verification (C) |
|---|---|---|
| Question | "Same person across sources?" | "Is this the enrolled resident?" |
| Gallery | Consented test participants + dev data (MVP); no persistent watchlist | Consented residents only |
| Store/key | Separate | Separate; unreachable from A/B path (D-04) |
| Primary outcome | match / no_match / uncertain / insufficient_quality (1:N policy, `07_decision_policy.md`) | verified / not_verified / uncertain / insufficient_quality (1:1 policy, `07a_verification_policy_1to1.md`) |
| Decision rule | Threshold + margin over second-best candidate (1:N) | Threshold only, calibrated against impostor FMR (1:1, D-12) |
| Engine | Shared components | Reuses validated components |
| Consequence | Review assist only | Door/access outcome + manual fallback |

## 2. Flow: Enroll → Verify → Decide → Audit

| Stage | Steps | Requirements |
|---|---|---|
| **1 Enroll** | Voluntary, documented consent → identity check through an approved process (**TO CONFIRM** how) → capture face sample(s) with quality gate → create encrypted template → store minimal resident record → give non-biometric alternative | Consent record stored; plain-language purpose; withdrawal and deletion path; no enrollment without consent; quality gate on enrollment sample |
| **2 Verify** | Resident selects their record (card or ID — **TO CONFIRM**) → fresh face sample at entrance → quality gate → liveness/anti-spoof check **if validated** → compare against **only** the selected resident's record → similarity + 1:1 threshold policy (`07a_verification_policy_1to1.md`, D-12) | No raw video retained by default; failed/uncertain → retry or fallback; strict threshold per path targets (D-05) |
| **3 Decide** | `verified` → normal access via door system; `not_verified` / `uncertain` / `insufficient_quality` → offer retry then manual/staffed or non-biometric fallback; event logged | Never a disciplinary or high-impact decision from a face match alone (BP §08); log decision + reason code; access fallback always available; staffed override |
| **4 Audit** | Log minimal access event: time, outcome, reason code, template ID (not template), model_version, calibration_id, review status; restrict access; apply retention/deletion; periodic access review | Retention periods **TO CONFIRM**; deletion on withdrawal/expiry; no admin bulk export by default |

Decision rules, outcomes and test cases for the verify stage are in `07a_verification_policy_1to1.md`. Denial is staff-confirmed by default (G-07).

## 3. Non-negotiable safeguards (BP §08)

- Informed, lawful enrollment; practical non-biometric alternative so access never depends on biometrics alone.
- Never use a celebrity dataset (CelebA) as the resident gallery.
- Encrypt templates and sensitive records in transit and at rest; restrict administrative access.
- Explicit retention periods and deletion procedures; avoid retaining raw video by default.
- Never make disciplinary or high-impact decisions solely from an automated face match.
- Test spoofing, false acceptance, false rejection and demographic performance before any live pilot.

## 4. Roles (TO CONFIRM)

| Role | Enroll | View | Update | Delete | Audit |
|---|---|---|---|---|---|
| Resident | own enrollment | own record | own record (request) | own record (request) | — |
| Access admin | ? | ? | ? | ? | — |
| Reviewer | — | access events | — | — | view |
| Security/admin | — | — | — | — | view/export restricted |

All cells are **TO CONFIRM** (D-04).

## 5. Spoof-testing plan (before live pilot)

| ID | Test | Pass criterion |
|---|---|---|
| SP-01 | Printed photo, phone screen, video replay | Recorded outcomes; threshold/liveness behavior documented. No claim until measured |
| SP-02 | Mask / 3D prop if feasible | same |
| SP-03 | Low light, glare, partial occlusion | Error rates + fallback rate recorded |
| SP-04 | Genuine resident false-rejection test (repeated attempts) | FNMR + fallback rate recorded |
| SP-05 | Impostor pair tests | FMR measured against the strict hostel target once set |
| SP-06 | Demographic slice tests | Rates by slice, with sample sizes and caveats |

No numeric pass thresholds are set yet; targets are **TBD after baseline** with named approver (D-05). Slices require legal/privacy review before collection.

## 6. Pilot gating criteria

A live hostel pilot starts only when all are true:

- [ ] Legal/privacy review completed and signed (J-01/J-02/J-10)
- [ ] Consent text approved; enrollment and withdrawal process ready
- [ ] Non-biometric fallback operational and staffed
- [ ] Templates encrypted in transit/at rest; keys managed; access roles defined
- [ ] Retention/deletion policy approved and implemented; raw video off by default
- [ ] Model card complete for every component; calibration on hostel-domain consented data
- [ ] Spoof, false-accept, false-reject and demographic tests completed and accepted against approved targets
- [ ] Threat model updated and security testing complete
- [ ] Human-review and incident procedures in place
- [ ] Pilot limited in time, users and scope, with an evaluation plan and stop criteria

## 7. Open items

| Item | Status |
|---|---|
| Enrollment identity-proofing method | TO CONFIRM |
| Liveness/anti-spoof component and validation | TO CONFIRM |
| Hostel-specific FMR/FNMR targets + approver | TBD after baseline (D-05) |
| Retention periods (templates, events) | TO CONFIRM |
| Fallback mechanism (staffed check / card) | TO CONFIRM |
| Roles and access approval flow | TO CONFIRM (D-04) |
| How the resident selects their record (card or ID) | TO CONFIRM (D-12) |
| Whether access denial is automated or staff-confirmed | TO CONFIRM; default staff-confirmed |
