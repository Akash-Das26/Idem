# Consent Template — Stage-2 Consented Test Set

This is a template only. It must be reviewed and adapted by the project team and
the responsible institution before any person is asked to take part. Do not
collect images without a signed copy of the final form. Keep signed consent
records separate from the images, in a locked or access-controlled location.

## 1. What we collect

- Photographs or short video frames of your face from the conditions listed below.
- A pseudonymous participant ID (for example `P001`), not your name, in the image
  manifest.
- Condition tags for each image: lighting, angle, distance, occlusion and device.
- The consent ID that links the image set to the signed consent record.

We do **not** collect your name, phone number, address, student ID or other direct
identifiers in the image manifest. The signed consent sheet is stored separately.

### Capture matrix (10–30 participants)

For each participant, capture the available conditions:

| Condition | Values |
|---|---|
| Lighting | bright, dim, backlit |
| Angle | frontal, +30°, −30°, +45°, −45° |
| Distance | about 1–6 m (real distance or realistic crop/downscale) |
| Occlusion | none, glasses, mask, cap |
| Device | phone camera, webcam, any available CCTV-like camera |
| Repetition | several frames per condition where practical |

You may decline any condition or stop at any time. No condition is mandatory.

## 2. Why we collect it

- To test whether the Idem face re-identification prototype works under varied
  lighting, angle, distance, occlusion and camera types.
- To report measurement results separately from public celebrity datasets.
- The data will **not** be used for live surveillance, watchlists, hostel access
  control, commercial products or any decision about a person.

## 3. Who can see it and where it is stored

- The project team only. Access is limited to team members who need it for this
  academic mini-project.
- Images are encrypted at rest with a key held in an environment variable
  (`IDEM_CONSENT_KEY`) and stored under a gitignored folder (data/consented/).
- Raw images must not be committed to Git, uploaded to public sites, or shared
  outside the team.
- Reports contain only aggregate metrics, pseudonymous IDs and condition tags.

## 4. Retention and deletion

- Retention period: **to be filled in by the team / institution** (for example,
  6 months after the project review, or earlier on withdrawal).
- You may withdraw consent at any time by contacting the team. No reason is
  needed. On withdrawal, the team runs the deletion script
  (`scripts/delete_consented.py`) for your participant ID or consent ID. This
  removes your encrypted files, index entries and evaluation list entries, and
  records the deletion event. The deletion log does not contain image data.
- After the retention period, the team deletes the encrypted folder and any
  backups using the same deletion script / storage clean-up.

## 5. Risks and your rights

- Taking part is voluntary. You can skip any photo or stop at any time.
- Photos of faces are sensitive personal data. The team reduces risk by taking
  only the listed conditions, using pseudonymous IDs, encrypting at rest and
  limiting access.
- You can ask what data is held about your participant ID and ask for deletion.
- No automated decision will be made about you. No performance claim about any
  individual will be published.
- Participation is limited to people aged 18 or over unless a reviewed process
  for guardians and minors exists.

## 6. Contact

- Project contact (name and email): **to be filled in by the team**.
- Institution / faculty contact: **to be filled in by the team**.

## 7. Participant statement

I have read and understood this form. I had the chance to ask questions. I agree
to take part in this image collection for the stated academic project. I know that
I can withdraw at any time.

- Participant pseudonym / ID: `________________`
- Consent ID: `________________`
- Signature: `________________`  Date: `________________`
- Team member collecting: `________________`  Date: `________________`
- Consent version / date reviewed: `________________`
- Allowed conditions (tick or write): `________________`

---

## Machine-readable records

Keep two CSV files outside Git (for example under data/consented_raw/):

consents CSV file:

    consent_id,person_id,status,granted_date,expires_date,notes
C-2026-001,P001,active,2026-12-19,,

manifest CSV file:

    image_path,person_id,consent_id,lighting,angle_deg,distance_m,occlusion,device,captured_date,notes
P001/bright_frontal.jpg,P001,C-2026-001,bright,0,1.5,none,webcam,2026-12-19,

Then run `scripts/ingest_consented.py` (see its docstring) to validate the
manifest, encrypt the images at rest and build the identity-disjoint lists.
