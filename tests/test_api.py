"""API auth, role enforcement, endpoints and audit tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from idem.api.app import create_app
from idem.storage.sqlite_store import SqliteStore, TemplateCipher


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
    cipher = TemplateCipher(TemplateCipher.generate_key())
    store = SqliteStore(tmp_path / "api.sqlite3", cipher=cipher)
    app = create_app(store=store)
    with TestClient(app) as test_client:
        yield test_client
    store.close()


def headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_health_requires_no_auth(client):
    response = client.get("/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["audit_chain_ok"] is True
    assert body["source_count"] == 0
    assert "sources" not in body


def test_health_hides_source_details(client):
    response = client.post(
        "/v1/observations", json=valid_record("obs-health-1"), headers=headers("source-token")
    )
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
    response = client.post("/v1/observations", json=valid_record(), headers=headers("source-token"))
    assert response.status_code == 201
    assert response.json()["accepted"] is True
    bad = valid_record("obs-bad")
    bad["timestamp"] = "not-a-date"
    response = client.post("/v1/observations", json=bad, headers=headers("source-token"))
    assert response.status_code == 422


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
