# Dataset Terms

This repository downloads no datasets. This file records the license/terms status that must be resolved by the project owner before any real-person data is used. Status values follow `docs/14_open_decisions_and_assumptions.md`.

## CelebA (DS-01)

- What: ~200k celebrity face images with annotations, public figures.
- Source: official page `https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html` (CUHK Multimedia Laboratory); official Google Drive folder `https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8?resourcekey=0-5BR16BdXnb8hVj6CNHKzLg`.
- Terms checked: **2026-12-19** against the official page "Agreement" section (verified live; page returns HTTP 200).
- Official agreement text (quoted from the page):
  - "The CelebA dataset is available for **non-commercial research purposes** only."
  - "All images of the CelebA dataset are obtained from the Internet which are not property of MMLAB, The Chinese University of Hong Kong. The MMLAB is not responsible for the content nor the meaning of these images."
  - "You agree **not to** reproduce, duplicate, copy, sell, trade, resell or exploit for any commercial purposes, any portion of the images and any portion of derived data."
  - "You agree **not to** further copy, publish or distribute any portion of the CelebA dataset. Except, for internal use at a single site within the same organization it is allowed to make copies of the dataset."
  - "The MMLAB reserves the right to terminate your access to the CelebA dataset at any time."
  - "The face identities are released upon request for research purposes only."
- License/terms status: **CONFIRMED for non-commercial research use only** (DG-01, G-06 terms verified). Owner sign-off for this academic mini-project use: given in the project-owner instruction of 2026-12-19 to run Stage-1 evaluation on CelebA. Not a licence for operational or commercial use.
- Use in this run: bore non-commercial academic Stage-1 development and baseline evaluation only (`docs/09_evaluation_plan.md`). Images and embeddings stay local under gitignored data/; only aggregate metrics, plots and reports are committed. No images are redistributed (`docs/PROGRESS.md`, `docs/decisions.md` D-25).
- Not permitted: operational identity gallery, resident/hostel gallery, live surveillance, any claim about CCTV/drone/hostel performance, redistribution, any commercial or derived-data exploitation.
- Privacy: no consent from subjects; public dataset; bias and domain gap (stills, not video).
- Derived models/data: the agreement forbids exploiting "any portion of the images and any portion of derived data" for commercial purposes. Treat thresholds, embeddings and any fine-tuned model as research-only and do not redistribute them.
- Subset used: img_align_celeba (aligned and cropped images, 202,599 images, 178x218), identity_CelebA.txt, list_attr_celeba.csv and list_eval_partition.txt. The unaligned img_celeba.7z originals were not downloaded because the local disk had ~15 GB free and the archive plus extraction would not fit. This is recorded as a caveat in evaluation reports.
- Download record (2026-12-19): the official CUHK Google Drive folder returned "Too many users have viewed or downloaded this file" / quota exceeded (HTTP 401/403) for every file, so downloads from it failed. The images and attribute CSV were downloaded from the Kaggle mirror explicitly allowed by the evaluation instructions: `https://www.kaggle.com/datasets/jessicali9530/celeba-dataset` (Kaggle licence metadata: "other"; the CUHK non-commercial research terms above apply). File: data/celeba/celeba-dataset.zip (1,427,750,792 bytes), SHA256 not recorded for the archive. identity_CelebA.txt (MD5 `32bd1bd63d3c78cd57e08160ec5ed1e2`, SHA256 `c6143857c3e2630ac2da9f782e9c1232e5e59be993a9d44e8a7916c78a6158c0`) and list_eval_partition.txt (MD5 `d32c9cbf5e040fd4025c592c306e6668`, SHA256 `fc955bcb3ef8fbdf7d5640d9a8693a8431b5f2ee291a5c1449a1549e7e073fe7`) were fetched from the Internet Archive copy `https://archive.org/download/celeba/` because the Kaggle archive has no identity file. Both MD5 values match the official file list used by torchvision. list_attr_celeba.csv (SHA256 `67be7fa3c3a2a58013c78a6312ef26edfcb139109d5e8bf9727acc286566a286`) comes from the Kaggle archive. All files live under gitignored data/celeba/.
- No images, embeddings or derived weights are committed. Only aggregate metrics, plots, pseudonymous/CelebA image IDs and hashes go into `eval/results/`.
- Download record (2026-12-27, work-plan Phases 3/4 validation work): the Kaggle archive was not available on this machine, so the same aligned `img_align_celeba` images were fetched from two Hugging Face mirrors under gitignored `data/celeba/`: `https://huggingface.co/datasets/huggan/CelebA-faces-with-attributes` (132 parquet files, 1.35 GB) and `https://huggingface.co/datasets/student/celebA` `Dataset.zip` (1,414,826,162 bytes, SHA256 `9464985fa6cfc84d0fe6b87a6e4f07a275c8bd3dfc8abd713218765de7d62306`). Eleven of the 132 Hugging Face parquet files had valid SHA256 values in the repository file tree but were not readable parquet files (bad footer), so the first export was incomplete; the `https://huggingface.co/datasets/student/celebA` zip contained all 202,599 named JPEGs (`000001.jpg`..`202599.jpg`) and replaced the missing files. The image folder now has 202,599 JPEGs with 0 missing identity rows and 0 extra images (export record: `data/celeba/export_record.json`, local only). `data/celeba/Anno/identity_CelebA.txt` (SHA256 `c6143857c3e2630ac2da9f782e9c1232e5e59be993a9d44e8a7916c78a6158c0`) came from `https://archive.org/download/celeba/Anno/identity_CelebA.txt`; `data/celeba/list_attr_celeba.txt` (SHA256 `f0e5da289d5ccf75ffe8811132694922b60f2af59256ed362afa03fefba324d0`) came from the same archive and was converted to `data/celeba/list_attr_celeba.csv` with 202,599 rows. The CelebA non-commercial research terms above still apply; no images or embeddings are committed, and the test split was not evaluated by the validation-only runs.

## LFW (sanity benchmark, optional)

- What: Labeled Faces in the Wild, 13,233 news-photo faces, 5,749 identities; standard 6,000-pair 10-fold protocol.
- Source: official page `http://vis-www.cs.umass.edu/lfw/` (not reachable from this machine on 2026-12-19; connection timed out). Archived page: `https://web.archive.org/web/20250105180242/http://vis-www.cs.umass.edu/lfw/`.
- License/terms status: **UNCLEAR — NOT DOWNLOADED.** The official page states a disclaimer ("No matter what the performance of an algorithm on LFW, it should not be used to conclude that an algorithm is suitable for any commercial purpose") but no licence or terms of use for the images or pair lists. The images are third-party news photographs. A 2021 NeurIPS paper and a 2026 dataset note both record that LFW has no licence. Per the evaluation instructions, an unclear-terms dataset must not be downloaded without an owner decision.
- Decision: skipped in the 2026-12-19 evaluation run pending an owner decision. No LFW images, pair lists or scores were downloaded or computed.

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

1. CelebA terms are recorded above (non-commercial research only). Keep all use research-only and local; never commit images, embeddings or derived weights.
2. Decide whether to approve LFW use despite its unclear licence. Until then, LFW stays skipped.
3. Complete written consent for the Stage-2 consented set before collecting any team/volunteer images (`docs/CONSENT_TEMPLATE.md`).
4. For any future real-person data, update `docs/14_open_decisions_and_assumptions.md` (DS-01, DG-01, G-06) with the decision.
