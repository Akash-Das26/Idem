# 16 — People, Legal and Privacy Checklist (Phase 7)

**Status: PREPARED — NOT SIGNED OFF.** This checklist is a template for the
project owner, legal/privacy reviewers and named approvers. It is not approval,
not legal advice and not a sign-off. No Stage-2 consented data, target-domain
pilot data or operational data was collected. The hostel path and live drone
control remain design-only and were not implemented or piloted.

Use this checklist together with `docs/02_lawful_use_privacy_plan.md`,
`docs/CONSENT_TEMPLATE.md`, `docs/12_hostel_biometric_design.md`,
`docs/PRIVACY_AND_RETENTION.md`, `docs/04_dataset_register.md` and
`docs/DATASET_TERMS.md`.

## 1. Roles and authority (must be filled in before any collection)

| Role | Name | Decision / responsibility | Status |
|---|---|---|---|
| Project owner / data controller | ____________________ | Approves scope, budget, data use and retention | NOT NAMED |
| Accuracy-target approver (D-05) | ____________________ | Accepts error/latency targets for a stated use | NOT NAMED |
| Privacy reviewer | ____________________ | Reviews lawful basis, notice, minimisation and rights | NOT NAMED |
| Legal reviewer | ____________________ | Reviews biometric/privacy law, consent validity and drone rules | NOT NAMED |
| Security reviewer | ____________________ | Reviews keys, access, retention purge, signing and TLS | NOT NAMED |
| Incident / withdrawal contact | ____________________ | Handles withdrawal, deletion and complaints | NOT NAMED |

The plan rule applies: **silence is not approval**. A blank row is not consent.

## 2. Lawful basis and purpose

- [ ] Purpose is written down, specific and limited to the planned research/pilot.
- [ ] Lawful basis is identified for each jurisdiction where people or footage are
      located (for example explicit consent, or another legally reviewed basis).
- [ ] Necessity and proportionality are recorded: why face re-identification is
      needed instead of a less intrusive method.
- [ ] No use for real-time identification, watchlists, discipline, policing,
      access denial or any high-risk decision is approved.
- [ ] The project owner has confirmed whether a data protection impact assessment
      (DPIA) or equivalent is required and has recorded the outcome.
- [ ] Special-category biometric data rules are reviewed by the legal reviewer.

## 3. Consent and participant information

- [ ] Written consent uses `docs/CONSENT_TEMPLATE.md` or an approved local version.
- [ ] Consent explains the purpose, data types, storage, retention, access,
      sharing, withdrawal and who to contact.
- [ ] Consent is voluntary, specific, informed, documented and revocable.
- [ ] Separate consent is obtained for each data type and use (images, video,
      drone footage, multi-source capture, demonstration material).
- [ ] Parent/guardian consent and safeguarding rules are defined for anyone under
      18; no minors are enrolled without approval.
- [ ] Bystander notice and signage are planned where footage may capture people
      who are not participants.
- [ ] Participants receive the withdrawal procedure and contact before capture.
- [ ] No consent is signed by the coding team on behalf of participants.

## 4. Data collection and minimisation

- [ ] Collection is limited to the minimum number of participants, frames and
      attributes needed for the approved test.
- [ ] The Stage-2 consented set is not collected until Sections 1–3 are signed.
- [ ] Target-domain footage requires separate legal review and written approval.
- [ ] Drone footage requires aviation, privacy and property-owner review; live
      drone control is out of scope.
- [ ] No hostel implementation, resident gallery or operational use occurs in
      this phase.
- [ ] Data stays under gitignored `data/`; no images, crops, embeddings, keys or
      checkpoints are committed to Git.

## 5. Security, retention and withdrawal

- [ ] Consent records map to pseudonymous participant IDs.
- [ ] Encrypted storage uses `scripts/ingest_consented.py` with a strong
      `IDEM_CONSENT_KEY` kept outside Git.
- [ ] Access is role-based and logged; only named reviewers can decrypt for review.
- [ ] Retention periods are written down for images, templates, logs, anomalies
      and audit records.
- [ ] Withdrawal and deletion use `scripts/delete_consented.py`; the procedure is
      tested with dummy records before real collection.
- [ ] Backups and review copies follow the same retention and deletion rules.
- [ ] Security review covers source signing, TLS, replay window and key rotation
      (`docs/15_source_signing_and_tls.md`).

## 6. Model, licence and third-party review

- [ ] Dataset terms are recorded and approved before download/use
      (`docs/04_dataset_register.md`, `docs/DATASET_TERMS.md`).
- [ ] CelebA use stays non-commercial research-only and local; no operational
      gallery and no redistribution.
- [ ] Any new model or training data passes the licence screen and is recorded in
      `models/MODELS.lock` or the dataset register.
- [ ] Derived thresholds, embeddings and fine-tuned weights are treated as
      research-only where the source terms require it.
- [ ] No paid service is enabled without owner approval.

## 7. Evaluation and claims

- [ ] Phase 6 (INT8 and 30-minute soak) starts only after both accuracy gates pass
      with recorded evidence or the owner explicitly changes the gate rule.
- [ ] Reports state the data, split hashes, model versions and caveats honestly.
- [ ] Fairness and robustness limits are shown; no claim of perfect or
      operational accuracy is made.
- [ ] Stub outputs remain labelled "not evidence".

## 8. Sign-off (only named humans may sign)

| Check | Reviewer name | Role | Date | Decision (approved / rejected / conditions) |
|---|---|---|---|---|
| Lawful basis and privacy review | ____________________ | ______________ | __________ | ____________________ |
| Consent wording and process | ____________________ | ______________ | __________ | ____________________ |
| Drone / target-domain legal review | ____________________ | ______________ | __________ | ____________________ |
| Hostel path design review (if ever proposed) | ____________________ | ______________ | __________ | ____________________ |
| Security and retention review | ____________________ | ______________ | __________ | ____________________ |
| Accuracy-target approver (D-05) | ____________________ | ______________ | __________ | ____________________ |

**Do not collect data, enroll real people, deploy a pilot or start live drone
control while any required row is blank or marked NOT APPROVED.**
