# Dataset Terms

This repository downloads no datasets. This file records the license/terms status that must be resolved by the project owner before any real-person data is used. Status values follow `docs/14_open_decisions_and_assumptions.md`.

## CelebA (DS-01)

- What: ~200k celebrity face images with annotations, public figures.
- Source: official CelebA distribution (CUHK MMLab); verify the exact URL and terms at the source before use.
- License/terms status: **TO CONFIRM (DG-01, G-06)**. Not verified by this run. The commonly cited terms restrict use to **non-commercial research**; redistribution of images is restricted.
- Permitted use (plan): pipeline development and Stage-1 baseline evaluation only, within its terms (`docs/09_evaluation_plan.md`).
- Not permitted: operational identity gallery, resident/hostel gallery, live surveillance, any claim about CCTV/drone/hostel performance, redistribution.
- Privacy: no consent from subjects; public dataset; bias and domain gap (stills, not video).
- Derived models: check whether the terms extend to derived embeddings/models before sharing.

## Consented test data (DS-02)

- Internal consent form + authorization record (`docs/02_lawful_use_privacy_plan.md` §5); not collected yet.
- Required for Stage-2 condition testing and 5–6 source simulation with real faces.

## Target-domain and operational data (DS-03, DS-04)

- Not collected. Requires legal/privacy review, authorization records and, for drone footage, aviation/privacy check. Architecture only; no live flight features.

## Galleries (DS-05, DS-06)

- Hostel gallery: consented residents only, separate store and key, never reachable from re-ID path.
- Re-ID dev/test gallery: consented participants + dev data embeddings; short-lived recent store; not a watchlist.

## Rules

1. Do not download or add a dataset without recording license/terms and owner approval first.
2. Every observation carries `provenance.data_origin` so reports can filter datasets.
3. Stub outputs are marked "not evidence".
4. Never use CelebA or other research data as an operational identity gallery.

## Next step for the owner

1. Read the official CelebA terms and record: license name, version/date checked, allowed/forbidden uses, reviewer.
2. If approved, provide an approved embeddings export (`.npz`: `embeddings`, `identities`, `image_ids`) or approved split files and run `scripts/run_eval.py`.
3. Update `docs/14_open_decisions_and_assumptions.md` (DS-01, DG-01, G-06) with the decision.
