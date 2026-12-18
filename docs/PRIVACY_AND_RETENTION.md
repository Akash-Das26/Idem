# Privacy and Retention

Companion to `docs/02_lawful_use_privacy_plan.md`. Defaults are in `configs/default.yaml` under `privacy`.

## Data minimisation defaults

| Item | Default | Implementation |
|---|---|---|
| Raw frames / video | Not persisted (`store_raw_frames: false`); in-memory only during processing | `src/idem/pipeline/single_stream.py`; `frame_ref` is null unless enabled |
| Face crops | Not persisted (`store_face_crops: false`) | `face_crop_ref` is null |
| Embeddings (templates) | Stored only for enrolled identities; encrypted at rest (Fernet) | `src/idem/storage/sqlite_store.py` |
| Recent observations | In-memory TTL store (default 30 min window); not a persistent watchlist | `src/idem/gallery/memory.py` |
| Decisions, anomalies | Metadata only: IDs, scores, versions, rule, explanation | SQLite tables |
| Logs | IDs and scores only; no images, embeddings or tokens | `src/idem/common/logging.py` |

## Retention defaults

| Store | Default retention | Mechanism |
|---|---|---|
| Observations and decisions (`events`) | 30 days | `SqliteStore.purge()` |
| Anomalies | 90 days | `SqliteStore.purge()` |
| Audit log | 365 days | `SqliteStore.purge()`; hash chain remains verifiable after prefix purge |

Periods are defaults pending confirmation (A-09, G-05 in `docs/14_open_decisions_and_assumptions.md`). Change them in config; run purge on a schedule.

## Consent and deletion

- Enrollment requires `consent_recorded: true` and an actor; otherwise refused (`PermissionError` / HTTP 403). See `POST /v1/gallery/identities` in `docs/API.md`.
- `delete_identity` removes the identity row and all encrypted templates. Audit entries of the enrollment/deletion remain for accountability.
- Withdrawal procedure for consented test footage is defined in `docs/02_lawful_use_privacy_plan.md`; operational process is TO CONFIRM.

## Boundaries

- CelebA is a development-only dataset under its terms; it must never be used as a resident or operational gallery.
- The hostel path has its own gallery, key and thresholds and is unreachable from the camera/drone path (D-04).
- No high-impact or disciplinary action follows from an automated face match alone. Anomalies are review signals only.
- Drone work is architecture only: no pursuit, interception or enforcement outputs.
