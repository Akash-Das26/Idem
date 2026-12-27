# 15 — Source Signing, Key Rotation and TLS Deployment

Status: implemented and tested in code; the TLS examples are deployment templates and were **not** exercised against a real proxy or certificate in this session. This guide supports threat T-07 (`docs/03_threat_model.md`). It does not make the prototype production-ready.

## 1. Why source signing

Source nodes post observations to `POST /v1/observations` with a bearer role token. A bearer token alone does not prove that the body was not changed in transit or replayed. Source signing adds an HMAC-SHA256 signature over the exact request bytes, with a timestamp and a key id. The observation schema stays at `0.1.1`: signing uses HTTP headers, not new observation fields.

## 2. Design (decision D-36, `docs/decisions.md`)

- Headers on `POST /v1/observations`:
  - `X-Idem-Key-Id`: signing key identifier (`[A-Za-z0-9._-]{1,64}`).
  - `X-Idem-Timestamp`: timezone-aware RFC 3339 timestamp (e.g. `2026-12-27T12:00:00Z`).
  - `X-Idem-Signature`: lowercase hex HMAC-SHA256.
- Signed message bytes: `METHOD + "\n" + PATH + "\n" + TIMESTAMP + "\n" + BODY`. Method is `POST`, path is the fixed route `POST /v1/observations`, `BODY` is the exact request body bytes.
- Keys come from `IDEM_SOURCE_SIGNING_KEYS`, a JSON object mapping key id to secret (secret length at least 32 characters). Example: `IDEM_SOURCE_SIGNING_KEYS={"k2026a":"<secret>"}`.
- The server accepts every configured key id at once. This is what makes rotation possible without a flag day.
- `IDEM_SOURCE_SIGNING_MAX_SKEW_S` sets the allowed clock difference between `X-Idem-Timestamp` and server UTC time (default 300 s, maximum 86400 s).
- Verified signatures are kept in an in-memory replay window for `2 × max_skew_s`; a repeated signature inside the window is rejected. The window is per server process, so a restart clears it; the timestamp window still applies. Running several API processes with one shared replay view is **TO CONFIRM** before multi-process deployment.
- Request checks fail closed: missing headers, unknown key id, stale or future timestamp, malformed signature, bad HMAC, or replay returns HTTP `401`. Oversized bodies (above 1 MiB) return `413`. Schema errors after signature verification return `422`.
- The API refuses to start if `IDEM_SOURCE_SIGNING_KEYS` is missing or invalid (`SigningError`). The health endpoint still requires no auth, but the process will not serve unsigned observation traffic.
- Limits: a signing key authenticates possession of that key, not a specific `source_id`; all source nodes still share the source role token in this prototype. Per-source key binding and a shared replay store are **TO CONFIRM**.
- No secret values belong in the repo, configs, logs or chat. Provide keys from the environment or a secret manager.

Implementation: `src/idem/api/signing.py`, endpoint in `src/idem/api/app.py`, tests in `tests/test_source_signing.py` and `tests/test_api.py`.

## 3. Key rotation procedure (no downtime)

1. Generate a new random secret (at least 32 characters) and choose a new key id (e.g. `k2027a`).
2. Add the new key id to `IDEM_SOURCE_SIGNING_KEYS` on the server while keeping the old key. Deploy or restart the API. Both key ids now verify.
3. Update source nodes to sign with the new key id (and new secret). They can be rolled out one node at a time.
4. After every source node uses the new key and the old key's grace period has passed, remove the old key id from `IDEM_SOURCE_SIGNING_KEYS` and restart the API. Requests signed with the old key now return `401` with `unknown signing key id`.
5. Record the rotation date, key ids and who performed it in the operations log. Destroy the old secret.

If a key is suspected compromised: remove that key id immediately, add a replacement key, and update source nodes. Timestamp skew limits replay of old captured requests; replay windows limit repeats on the running process.

## 4. Signing example (Python client)

```python
import json
import requests
from idem.api.signing import sign_observation_body

body = json.dumps(observation, sort_keys=True, separators=(",", ":")).encode("utf-8")
headers = {
    "Authorization": f"Bearer {source_token}",
    "Content-Type": "application/json",
    **sign_observation_body(body, key_id="k2026a", secret=signing_secret),
}
response = requests.post(
    "https://api.example.invalid/v1/observations", data=body, headers=headers, timeout=10
)
```

The body must be signed exactly as sent. Do not re-serialize the JSON after signing. `scripts/fetch_models.py`-style examples are unaffected; this applies to observation posts only.

## 5. TLS deployment guide (templates, not tested)

Goal: tokens, signing headers, observation metadata and API responses never travel over plain HTTP outside a local loopback. TLS terminates at a reverse proxy on the same host or an ingress in front of the API.

### 5.1 API process

- Bind the API to loopback only: `uvicorn idem.api.app:create_app --factory --host 127.0.0.1 --port 8000`.
- Set `IDEM_SOURCE_TOKEN`, `IDEM_REVIEWER_TOKEN`, `IDEM_ADMIN_TOKEN`, `IDEM_TEMPLATE_KEY`, `IDEM_SOURCE_SIGNING_KEYS` from a secret manager or a root-readable environment file (`chmod 600`, outside the repo). Do not put them in shell history or committed files.
- Set `IDEM_DB_PATH` to a location with restricted permissions. Keep backups encrypted.
- Keep the API's own socket off the public interface. Firewall all ports except 443 at the proxy.

### 5.2 Nginx reverse proxy example

```nginx
server {
    listen 443 ssl;
    server_name api.example.invalid;

    ssl_certificate     /etc/letsencrypt/live/api.example.invalid/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/api.example.invalid/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    add_header Strict-Transport-Security "max-age=31536000" always;

    client_max_body_size 1m;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto https;
    }
}

server {
    listen 80;
    server_name api.example.invalid;
    return 301 https://$host$request_uri;
}
```

The signed `PATH` is the path the API sees (`/v1/observations`). If the proxy strips or rewrites a path prefix, source nodes must sign the path that reaches the API.

### 5.3 Caddy reverse proxy example

```caddy
api.example.invalid {
    reverse_proxy 127.0.0.1:8000
    request_body {
        max_size 1MB
    }
}
```

Caddy obtains and renews certificates automatically. Keep the admin API bound to loopback and protected.

### 5.4 Certificate and clock operations

- Use certificates from a trusted CA; automate renewal and test renewal before expiry.
- Clients must verify the server certificate (do not disable TLS verification).
- Keep the API host and all source nodes on NTP; the signing timestamp check depends on clock agreement.
- Serve only TLS 1.2 or 1.3; disable weak ciphers at the proxy.
- Rotate bearer tokens and signing keys on a schedule and after any suspected leak.
- Restrict dashboard/api access by network policy; the dashboard is a local review tool, not a public site.
- Log only request ids, source ids, key ids and status codes. Never log signatures, secrets, tokens or face data.

### 5.5 Checklist before any non-local deployment

- [ ] TLS proxy configured, certificate renewal tested, HTTP redirects to HTTPS.
- [ ] API bound to loopback; firewall allows only 443.
- [ ] Secret manager or `0600` env file holds tokens, keys and `IDEM_TEMPLATE_KEY`; no secrets in git.
- [ ] Source signing keys configured and rotated; source nodes sign exact bodies.
- [ ] NTP running on API host and source nodes.
- [ ] Replay window multi-process behaviour decided (shared store or single API process).
- [ ] Privacy and legal review completed (`docs/02_lawful_use_privacy_plan.md`); no live camera/drone/pilot data until approved.
- [ ] Logging and retention settings reviewed (`docs/SECURITY.md`, `docs/PRIVACY_AND_RETENTION.md`).
