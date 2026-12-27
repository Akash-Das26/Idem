# API

Service: `src/idem/api/app.py`, FastAPI. Start locally with `make api` (uses `uvicorn --factory`). Database: SQLite at IDEM_DB_PATH (default data/idem.sqlite3). Template encryption key: `IDEM_TEMPLATE_KEY` (Fernet key; never commit it). Source signing keys: `IDEM_SOURCE_SIGNING_KEYS` (required to start; see `docs/15_source_signing_and_tls.md`).

## Roles and tokens

| Role | Environment variable | Allowed endpoints |
|---|---|---|
| source | `IDEM_SOURCE_TOKEN` | `POST /v1/observations` |
| reviewer | `IDEM_REVIEWER_TOKEN` | `GET /v1/decisions`, `GET /v1/anomalies`, `POST /v1/review/{id}`, `GET /v1/models` |
| admin | `IDEM_ADMIN_TOKEN` | `POST /v1/gallery/identities`, `DELETE /v1/gallery/identities/{id}` |
| none | — | `GET /v1/health` |

Send `Authorization: Bearer <token>`. Missing/invalid token returns 401; wrong role returns 403; if the needed token is not configured the endpoint returns 503. Tokens are read from the environment only. All admin and review actions are written to the hash-chained audit log with actor and time.

## Endpoints

### `GET /v1/health`
No auth. Response:
```json
{"status": "ok", "time_utc": "2026-12-18T10:00:00+00:00", "source_count": 0, "audit_chain_ok": true}
```
The public health check returns only a source count. Source IDs, zones and timestamps are not exposed without a reviewer token.

### `POST /v1/observations` (source token + signed body)
Body: one Observation record that validates against `schemas/observation.schema.json` (schema 0.1.1). The exact body bytes must be signed with HMAC-SHA256; send `X-Idem-Key-Id`, `X-Idem-Timestamp` and `X-Idem-Signature` headers. Signing, key rotation and TLS steps are in `docs/15_source_signing_and_tls.md`. Unsigned, unknown-key, stale, replayed or tampered requests return `401`; bodies above 1 MiB return `413`.
```json
{
  "schema_version": "0.1.1",
  "observation_id": "obs-api-1",
  "source_id": "cam-01",
  "source_type": "camera",
  "timestamp": "2026-12-18T10:00:00+00:00",
  "ingested_at": "2026-12-18T10:00:01+00:00",
  "source_clock_offset_s": 0,
  "frame_ref": null,
  "face_crop_ref": null,
  "face_bbox": null,
  "quality": {"state": "usable", "score": 0.9, "issues": []},
  "model_version": "model-1.0.0",
  "model_versions": {"detector": "model-1.0.0"},
  "location_context": null,
  "provenance": {"adapter": "test", "is_stub": false, "data_origin": "development"}
}
```
Response `201`: `{"accepted": true, "observation_id": "obs-api-1", "quality_state": "usable", "model_version": "model-1.0.0"}`. Schema error returns `422` after signature verification.

### `GET /v1/decisions?source=&state=&since=` (reviewer token)
Filters are optional. `state` must be `match`, `no_match`, `uncertain` or `insufficient_quality`. `since` must be an ISO-8601 timestamp. Response: `{"count": N, "decisions": [...]}` where each item includes `decision_id`, `source_id`, `track_id`, `primary_outcome`, `reason_code`, `candidate_identity_id`, `top_score`, `second_score`, `margin_observed`, `threshold_version`, `model_version`, `quality_warning`, `review_required`.

### `GET /v1/anomalies?status=` (reviewer token)
Optional `status` filter (`pending`, `reviewed_no_action`, `reviewed_escalated`); any other value returns `422`. Response: `{"count": N, "anomalies": [...]}`. Every anomaly includes `rule_id`, `severity`, `observation_ids`, `source_ids`, `identity_ids`, `explanation`, `evidence`, `review_status`, `is_anomaly_proof` (always `false`).

### `POST /v1/review/{anomaly_id}` (reviewer token)
Body: `{"action": "confirm" | "reject" | "annotate", "note": "..."}`.
- `confirm` → `reviewed_escalated`
- `reject` → `reviewed_no_action`
- `annotate` → status unchanged, note stored
Response: review id, target id, action, new status, actor. Unknown id returns `404`.

### `POST /v1/gallery/identities` (admin token)
Enrollment requires `consent_recorded: true`; otherwise `403`. Body:
```json
{"identity_id": "alice", "embeddings": [[0.1, 0.2]], "model_version": "sface-2021dec@0ba9fbfa", "consent_recorded": true}
```
Templates are encrypted before storage. The audit actor is set by the server from the admin role (`admin:admin`); a client-supplied actor is ignored. Changing `model_version` for an existing identity requires deletion/re-enrollment (`409`). Response `201`: `{"enrolled": true, "identity_id": "alice", "templates": 1}`.

### `DELETE /v1/gallery/identities/{identity_id}` (admin token)
Deletes identity and all templates; response `{"deleted": true, "identity_id": "..."}` or `404`.

### `GET /v1/models` (reviewer token)
Returns config version, active model versions, registered models and threshold versions registered in SQLite.

## Example session
```bash
export IDEM_SOURCE_TOKEN=... IDEM_REVIEWER_TOKEN=... IDEM_ADMIN_TOKEN=... IDEM_TEMPLATE_KEY=...
export IDEM_SOURCE_SIGNING_KEYS='{"k2026a":"<at-least-32-character-secret>"}'
make api
curl -H "Authorization: Bearer $IDEM_REVIEWER_TOKEN" http://127.0.0.1:8000/v1/decisions
```

Signing an observation post in Python:
```python
import json, requests
from idem.api.signing import sign_observation_body

body = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
headers = {
    "Authorization": f"Bearer {source_token}",
    "Content-Type": "application/json",
    **sign_observation_body(body, key_id="k2026a", secret=signing_secret),
}
requests.post("http://127.0.0.1:8000/v1/observations", data=body, headers=headers, timeout=10)
```
