"""API auth, role enforcement, endpoints and audit tests."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from idem.api.app import create_app
from idem.api.signing import SigningError, sign_observation_body
from idem.storage.sqlite_store import SqliteStore, TemplateCipher

SIGNING_KEY_ID = "test-key"
SIGNING_SECRET = "test-signing-secret-0123456789abcdef"


def valid_record(obs_id: str = "obs-api-1") -> dict:
    return {
        "schema_version": "0.1.1",
        "observation_id": obs_id,
        "source_id": "cam-01",
        "source_type": "camera",
        "timestamp": "2026-12-18T10:00:00+00:00",
        "ingested_at": "2026-12-18T10:00:01+00:00",
        "source_clock_offset_s": 0,
        "frame_ref": None,
        "face_crop_ref": None,
        "face_bbox": None,
        "quality": {"state": "usable", "score": 0.9, "issues": []},
        "model_version": "model-1.0.0",
        "model_versions": {"detector": "model-1.0.0"},
        "location_context": None,
        "provenance": {"adapter": "test", "is_stub": False, "data_origin": "development"},
    }


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("IDEM_SOURCE_TOKEN", "source-token")
    monkeypatch.setenv("IDEM_REVIEWER_TOKEN", "reviewer-token")
    monkeypatch.setenv("IDEM_ADMIN_TOKEN", "admin-token")
    monkeypatch.setenv("IDEM_SOURCE_SIGNING_KEYS", json.dumps({SIGNING_KEY_ID: SIGNING_SECRET}))
    cipher = TemplateCipher(TemplateCipher.generate_key())
    store = SqliteStore(tmp_path / "api.sqlite3", cipher=cipher)
    app = create_app(store=store)
    with TestClient(app) as test_client:
        yield test_client
    store.close()


def headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def signed_body_and_headers(
    payload: dict,
    *,
    token: str = "source-token",
    key_id: str = SIGNING_KEY_ID,
    secret: str = SIGNING_SECRET,
    timestamp: str | None = None,
) -> tuple[bytes, dict[str, str]]:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    request_headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    request_headers.update(
        sign_observation_body(body, key_id=key_id, secret=secret, timestamp=timestamp)
    )
    return body, request_headers


def post_observation(client: TestClient, payload: dict, **kwargs: object):
    body, request_headers = signed_body_and_headers(payload, **kwargs)
    return client.post("/v1/observations", content=body, headers=request_headers)


def test_health_requires_no_auth(client):
    response = client.get("/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["audit_chain_ok"] is True
    assert body["source_count"] == 0
    assert "sources" not in body


def test_health_hides_source_details(client):
    response = post_observation(client, valid_record("obs-health-1"))
    assert response.status_code == 201
    body = client.get("/v1/health").json()
    assert body["source_count"] == 1
    assert "sources" not in body


def test_role_enforcement(client):
    assert client.get("/v1/decisions").status_code == 401
    assert client.get("/v1/decisions", headers=headers("wrong")).status_code == 403
    assert client.get("/v1/decisions", headers=headers("source-token")).status_code == 403
    response = client.get("/v1/decisions", headers=headers("reviewer-token"))
    assert response.status_code == 200


def test_non_ascii_bearer_token_is_rejected_without_500(client):
    response = client.get("/v1/decisions", headers={b"Authorization": b"Bearer t\xf6k\xe9n"})
    assert response.status_code == 403


def test_submit_observation_and_validate(client):
    response = post_observation(client, valid_record())
    assert response.status_code == 201
    assert response.json()["accepted"] is True
    bad = valid_record("obs-bad")
    bad["timestamp"] = "not-a-date"
    response = post_observation(client, bad)
    assert response.status_code == 422


def test_observation_requires_signature_headers(client):
    body = json.dumps(valid_record("obs-unsigned"), separators=(",", ":")).encode("utf-8")
    response = client.post(
        "/v1/observations",
        content=body,
        headers={**headers("source-token"), "Content-Type": "application/json"},
    )
    assert response.status_code == 401
    assert "missing source signature" in response.json()["detail"]


def test_tampered_replayed_and_unknown_key_observations_are_rejected(client):
    body, request_headers = signed_body_and_headers(valid_record("obs-replay"))
    assert client.post("/v1/observations", content=body, headers=request_headers).status_code == 201
    replay = client.post("/v1/observations", content=body, headers=request_headers)
    assert replay.status_code == 401
    assert "replayed" in replay.json()["detail"]

    body2, headers2 = signed_body_and_headers(valid_record("obs-tamper"))
    tampered = body2.replace(b"obs-tamper", b"obs-tamper2")
    assert client.post("/v1/observations", content=tampered, headers=headers2).status_code == 401

    body3, headers3 = signed_body_and_headers(
        valid_record("obs-unknown"), key_id="old-key", secret=SIGNING_SECRET
    )
    unknown = client.post("/v1/observations", content=body3, headers=headers3)
    assert unknown.status_code == 401
    assert "unknown signing key" in unknown.json()["detail"]

    stale_body, stale_headers = signed_body_and_headers(
        valid_record("obs-stale"), timestamp="2020-01-01T00:00:00Z"
    )
    assert (
        client.post("/v1/observations", content=stale_body, headers=stale_headers).status_code
        == 401
    )


def test_signed_malformed_json_returns_422(client):
    body = b"not json"
    request_headers = {
        "Authorization": "Bearer source-token",
        "Content-Type": "application/json",
        **sign_observation_body(body, key_id=SIGNING_KEY_ID, secret=SIGNING_SECRET),
    }
    response = client.post("/v1/observations", content=body, headers=request_headers)
    assert response.status_code == 422


def test_source_signing_key_rotation_at_api(tmp_path, monkeypatch):
    monkeypatch.setenv("IDEM_SOURCE_TOKEN", "source-token")
    monkeypatch.setenv("IDEM_REVIEWER_TOKEN", "reviewer-token")
    monkeypatch.setenv("IDEM_ADMIN_TOKEN", "admin-token")
    old_secret = "old-secret-0123456789abcdef0123456"
    new_secret = "new-secret-0123456789abcdef0123456"
    monkeypatch.setenv(
        "IDEM_SOURCE_SIGNING_KEYS",
        json.dumps({"k-old": old_secret, "k-new": new_secret}),
    )
    cipher = TemplateCipher(TemplateCipher.generate_key())
    store = SqliteStore(tmp_path / "rotation.sqlite3", cipher=cipher)
    with TestClient(create_app(store=store)) as first_client:
        old_body, old_headers = signed_body_and_headers(
            valid_record("obs-old-1"), key_id="k-old", secret=old_secret
        )
        new_body, new_headers = signed_body_and_headers(
            valid_record("obs-new-1"), key_id="k-new", secret=new_secret
        )
        assert (
            first_client.post("/v1/observations", content=old_body, headers=old_headers).status_code
            == 201
        )
        assert (
            first_client.post("/v1/observations", content=new_body, headers=new_headers).status_code
            == 201
        )
    # Remove the old key after the grace period: it is rejected, the new key works.
    monkeypatch.setenv("IDEM_SOURCE_SIGNING_KEYS", json.dumps({"k-new": new_secret}))
    with TestClient(create_app(store=store)) as second_client:
        old_body2, old_headers2 = signed_body_and_headers(
            valid_record("obs-old-2"), key_id="k-old", secret=old_secret
        )
        new_body2, new_headers2 = signed_body_and_headers(
            valid_record("obs-new-2"), key_id="k-new", secret=new_secret
        )
        assert (
            second_client.post(
                "/v1/observations", content=old_body2, headers=old_headers2
            ).status_code
            == 401
        )
        assert (
            second_client.post(
                "/v1/observations", content=new_body2, headers=new_headers2
            ).status_code
            == 201
        )
    store.close()


def test_app_refuses_to_start_without_valid_signing_config(monkeypatch):
    monkeypatch.delenv("IDEM_SOURCE_SIGNING_KEYS", raising=False)
    with pytest.raises(SigningError):
        create_app()
    monkeypatch.setenv("IDEM_SOURCE_SIGNING_KEYS", "not-json")
    with pytest.raises(SigningError):
        create_app()


def test_gallery_requires_consent_and_admin(client):
    payload = {
        "identity_id": "alice",
        "embeddings": [[1.0, 0.0, 0.0]],
        "model_version": "m1",
        "consent_recorded": False,
    }
    assert (
        client.post(
            "/v1/gallery/identities", json=payload, headers=headers("reviewer-token")
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/v1/gallery/identities", json=payload, headers=headers("admin-token")
        ).status_code
        == 403
    )
    payload["consent_recorded"] = True
    response = client.post("/v1/gallery/identities", json=payload, headers=headers("admin-token"))
    assert response.status_code == 201
    assert response.json()["templates"] == 1
    delete = client.delete("/v1/gallery/identities/alice", headers=headers("admin-token"))
    assert delete.status_code == 200
    assert (
        client.delete("/v1/gallery/identities/alice", headers=headers("admin-token")).status_code
        == 404
    )


def test_review_flow_and_audit(client):
    store: SqliteStore = client.app.state.store
    store.insert_anomaly(
        {
            "event_id": "an-1",
            "rule_id": "AN-01",
            "severity": "high",
            "observation_ids": ["o1"],
            "source_ids": ["cam-01"],
            "identity_ids": ["p1"],
            "explanation": "same identity two places",
            "evidence": {},
            "review_status": "pending",
            "created_at": "2026-12-18T10:00:00+00:00",
        }
    )
    listing = client.get("/v1/anomalies?status=pending", headers=headers("reviewer-token"))
    assert listing.status_code == 200
    assert listing.json()["count"] == 1
    review = client.post(
        "/v1/review/an-1",
        json={"action": "confirm", "note": "needs staff check"},
        headers=headers("reviewer-token"),
    )
    assert review.status_code == 200
    assert review.json()["review_status"] == "reviewed_escalated"
    assert (
        client.post(
            "/v1/review/missing", json={"action": "reject"}, headers=headers("reviewer-token")
        ).status_code
        == 404
    )
    assert store.verify_audit_chain()
    assert any(row["event"] == "review" for row in store.audit_rows())


def test_anomalies_invalid_status_returns_422(client):
    response = client.get("/v1/anomalies?status=bogus", headers=headers("reviewer-token"))
    assert response.status_code == 422


def test_enrollment_actor_is_server_derived(client):
    payload = {
        "identity_id": "bob",
        "embeddings": [[1.0, 0.0, 0.0]],
        "model_version": "m1",
        "consent_recorded": True,
        "actor": "spoofed-actor",
    }
    response = client.post("/v1/gallery/identities", json=payload, headers=headers("admin-token"))
    assert response.status_code == 201
    store: SqliteStore = client.app.state.store
    enroll_rows = [row for row in store.audit_rows() if row.get("event") == "gallery_enroll"]
    assert enroll_rows[-1]["actor"] == "admin:admin"


def test_enrollment_rejects_empty_or_ragged_embeddings(client):
    for embeddings in ([[]], [[1.0, 0.0], [1.0]]):
        payload = {
            "identity_id": "alice",
            "embeddings": embeddings,
            "model_version": "m1",
            "consent_recorded": True,
        }
        response = client.post(
            "/v1/gallery/identities", json=payload, headers=headers("admin-token")
        )
        assert response.status_code == 422


def test_models_endpoint(client):
    response = client.get("/v1/models", headers=headers("reviewer-token"))
    assert response.status_code == 200
    assert "active" in response.json()


def test_decisions_since_is_normalized_to_utc(client):
    store: SqliteStore = client.app.state.store
    for decision_id, created_at in (
        ("dec-1", "2026-12-18T09:00:00+00:00"),
        ("dec-2", "2026-12-18T10:00:00+00:00"),
    ):
        store.insert_decision(
            {
                "decision_id": decision_id,
                "created_at": created_at,
                "primary_outcome": "no_match",
            }
        )
    headers_reviewer = headers("reviewer-token")
    exact = client.get("/v1/decisions?since=2026-12-18T10:00:00Z", headers=headers_reviewer)
    assert exact.status_code == 200
    assert [item["decision_id"] for item in exact.json()["decisions"]] == ["dec-2"]

    offset = client.get("/v1/decisions?since=2026-12-18T05:30:00-05:00", headers=headers_reviewer)
    assert offset.status_code == 200
    assert offset.json()["count"] == 0

    naive = client.get("/v1/decisions?since=2026-12-18T10:00:00", headers=headers_reviewer)
    assert naive.status_code == 200
    assert [item["decision_id"] for item in naive.json()["decisions"]] == ["dec-2"]
