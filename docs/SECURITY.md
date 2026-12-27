# Security

Scope: the Idem prototype. This document records implemented controls and open items. The full threat analysis is in `docs/03_threat_model.md`.

## Implemented controls

| Control | Implementation | Test |
|---|---|---|
| Templates encrypted at rest | Fernet encryption in `src/idem/storage/sqlite_store.py`; key from `IDEM_TEMPLATE_KEY` env var; never stored in repo | `tests/test_audit_storage.py` (ciphertext at rest, missing key fails) |
| Audit log integrity | Append-only SQLite `audit_log` with `prev_hash` and `row_hash = SHA256(prev_hash || canonical_json(row))`; `verify_audit_chain()` | Tamper tests in `tests/test_audit_storage.py`, `tests/test_api.py` |
| Role-based API access | Separate source, reviewer, admin bearer tokens from env; constant-time comparison; admin/review actions audited | `tests/test_api.py` |
| Source payload signing and rotation | HMAC-SHA256 over method, path, timestamp and exact body bytes; `X-Idem-Key-Id` / `X-Idem-Timestamp` / `X-Idem-Signature` headers; multiple keys accepted for rotation; timestamp window + in-memory replay window; API refuses to start without configured keys | `tests/test_source_signing.py`, `tests/test_api.py`; guide `docs/15_source_signing_and_tls.md` |
| Consent gate | Enroll refuses unless `consent_recorded: true` and actor present | Gallery and API tests |
| Deletion completeness | `delete_identity` removes identity row and all encrypted templates | `tests/test_audit_storage.py`, `tests/test_api.py` |
| Retention purge | `purge()` deletes old observations/decisions/anomalies/audit rows using configurable retention days; chain still verifies after prefix purge | `tests/test_audit_storage.py` |
| No raw frames by default | `privacy.store_raw_frames: false`, `store_face_crops: false`; `frame_ref`/`face_crop_ref` are null in observations; frames stay in memory only | `tests/test_security_privacy.py` |
| Logging hygiene | JSON logger with correlation IDs; no images, embeddings or tokens logged | `tests/test_security_privacy.py` |
| Gallery path isolation | Separate gallery instances/keys for Re-ID vs hostel; cross-instance search returns empty | `tests/test_embedding_matching_gallery.py` |
| Model supply-chain pinning | `models/MODELS.lock` pins URL, SHA256 and license; `scripts/fetch_models.py` verifies; no pickle; ONNX only | `scripts/fetch_models.py --check` |
| Dependency hygiene | Exact pins in `requirements*.txt`; `pip-audit` in CI (documented ignore `CVE-2026-137940` until Pillow 13.1.0 is released; ImageMath is not used) | CI workflow |
| No secret in repo | Tokens and keys only via environment variables; `.env` and image/data patterns gitignored | `.gitignore`, pre-commit hooks |

## Deployment checklist (before any real data)

- [ ] Rotate and store API tokens and `IDEM_TEMPLATE_KEY` in a secret manager; restrict admin access.
- [ ] Run `docs/02_lawful_use_privacy_plan.md` review and name a legal/privacy reviewer.
- [ ] Configure retention periods (`docs/14_open_decisions_and_assumptions.md`, A-09/G-05) and run periodic purge.
- [ ] Serve behind TLS; do not expose the API directly on a public network (templates in `docs/15_source_signing_and_tls.md`, not tested).
- [ ] Configure source signing keys and rotate them (`docs/15_source_signing_and_tls.md`); source signing is implemented, but a shared multi-process replay store and per-source key binding are still TO CONFIRM.
- [ ] Replace the file-backed dashboard review actor with authenticated reviewer identity.
- [ ] Review `pip-audit` findings and model licenses at each release.
