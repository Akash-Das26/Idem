# 04 — Dataset Register

Purpose: track every dataset's license/terms, permitted use, risks and consent status (BP §01, §06, §07, §08). No dataset is cleared for operational use by this file. Verify each license/terms at the source before use (**TO CONFIRM**). No data is downloaded automatically by this repo.

## Register

| ID | Dataset | Type | License / terms | Permitted use (plan) | Not permitted | Consent status | Risks / notes |
|---|---|---|---|---|---|---|---|
| DS-01 | **CelebA** (celebrity faces) | Stills, ~200k images, public figures | **CONFIRMED for non-commercial research use only** (official CUHK terms checked 2026-12-19; see `docs/DATASET_TERMS.md`) | Pipeline development and baseline testing only (stage 1), within its terms | Resident gallery; operational identity gallery; live surveillance; any claim about hostel/CCTV/drone performance | No consent from subjects; public dataset | Stills, not video; studio-like quality; bias and domain gap; publicity/privacy concerns; derived models may carry restrictions |
| DS-02 | **Consented team test data** (team-recorded clips/images) | Short clips/images, varied lighting, angle, distance, occlusion | Internal consent form + authorization record (see `02_lawful_use_privacy_plan.md`) | Condition testing (stage 2); 5–6 source simulation via file adapters | Operational use without new consent; public release | Written consent required per participant; status **TO CONFIRM** | Small N; may not represent target population; withdrawal handling needed |
| DS-03 | **Target-domain pilot data** (consented camera/drone-like footage) | Purpose-collected footage | Internal consent + authorization; drone footage needs legal review first | Stage 3 pilot only, after legal review | Any deployment; any live drone operation before approval | Not collected yet | Drone/aviation rules; accidental bystander capture; storage/retention **TO CONFIRM** |
| DS-04 | **Operational validation set** (independent multi-source sequences) | Held-out multi-source sequences | Internal, restricted | Stage 4 system-level validation | Reuse as gallery enrollment | Not collected yet | Requires representative consent coverage; independent from train/dev |
| DS-05 | **Identity gallery — hostel (operational)** | Consented resident templates only | Consent + policy | Hostel verification only | Camera/drone path; development tests; CelebA never here | Per-resident written consent | Separate store/key; withdrawal/deletion process; **roles TO CONFIRM** |
| DS-06 | **Identity gallery — Re-ID dev/test** | Consented test participants + dev data embeddings | Consent / dataset terms | MVP matching tests; short-lived recent-observation store | Persistent watchlist; hostel path | Consent for test participants; TTL retention **TO CONFIRM** | Not an operational identity list (D-04) |

## Rules

1. **License screen is a gate** before any benchmarking or training (D-03): record license name, version/date checked, allowed uses, redistribution limits, and reviewer.
2. **Data-origin tag**: every observation stores its origin (`development`, `consented_test`, `target_pilot`, `operational`, `unknown`) so reports can filter datasets.
3. **CelebA boundary**: may appear in stage-1 pipeline/stub tests only. Never enroll a CelebA identity into a gallery used for hostel or operational matching.
4. **Stub-model reports** are labelled **"not evidence"** (D-08).
5. **Splits**: any experiment uses fixed, seeded, identity-disjoint splits recorded with hashes (see `09_evaluation_plan.md`). No test identities in training or threshold calibration.
6. **Withdrawal**: consent withdrawal removes the person's templates and test images at the next deletion run; procedure **TO CONFIRM**.

## Checklist to clear a new dataset

- [ ] Source URL and version/date recorded
- [ ] License/terms read and quoted; allowed/forbidden uses noted
- [ ] Consent or authorization record on file
- [ ] Storage location, encryption and retention set
- [ ] Identifier/identity-disjoint split rule defined
- [ ] Risks (bias, bystanders, minors, domain gap) noted
- [ ] Reviewer sign-off (name/role **TO CONFIRM**)

## Dataset gap log (blueprint silent → open)

| # | Gap | Status |
|---|---|---|
| DG-01 | CelebA license text verified 2026-12-19 (non-commercial research only); owner sign-off for Stage-1 academic evaluation recorded | CONFIRMED |
| DG-02 | Consent form wording and approver | TO CONFIRM |
| DG-03 | Retention period for test clips and templates | TO CONFIRM |
| DG-04 | Who may authorize target-domain footage | TO CONFIRM (D-10) |
| DG-05 | Size and demographic coverage targets for test/pilot sets | TO CONFIRM |
