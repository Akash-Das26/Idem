"""Audit chain, encrypted template store, deletion, retention and consent tests."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from idem.storage.audit import GENESIS_HASH, append_row, verify_chain
from idem.storage.sqlite_store import SqliteStore, StorageError, TemplateCipher


def make_store(tmp_path, with_cipher: bool = True) -> tuple[SqliteStore, TemplateCipher | None]:
    cipher = TemplateCipher(TemplateCipher.generate_key()) if with_cipher else None
    return SqliteStore(tmp_path / "idem.sqlite3", cipher=cipher), cipher


def test_audit_chain_verifies_and_detects_tamper(tmp_path):
    rows: list[dict] = []
    append_row(rows, {"event": "a", "n": 1})
    append_row(rows, {"event": "b", "n": 2})
    assert rows[0]["prev_hash"] == GENESIS_HASH
    assert verify_chain(rows)
    rows[1]["n"] = 999
    assert not verify_chain(rows)


def test_sqlite_audit_tamper_detected(tmp_path):
    store, _ = make_store(tmp_path)
    store.append_audit({"event": "x", "actor": "admin"})
    store.append_audit({"event": "y", "actor": "admin"})
    assert store.verify_audit_chain()
    store._conn.execute('UPDATE audit_log SET row_json = \'{"event":"tampered"}\' WHERE seq = 1')
    store._conn.commit()
    assert not store.verify_audit_chain()
    store.close()


def test_templates_encrypted_at_rest_and_deletion_complete(tmp_path):
    store, cipher = make_store(tmp_path)
    assert cipher is not None
    embedding = np.array([0.123456, -0.654321, 0.999999], dtype=np.float32)
    store.enroll_identity(
        "alice", embedding, model_version="m1", actor="admin", consent_recorded=True
    )
    loaded = store.load_templates("alice")
    assert len(loaded) == 1
    assert np.allclose(loaded[0], embedding)
    raw = (tmp_path / "idem.sqlite3").read_bytes()
    assert b"0.123456" not in raw
    assert store.delete_identity("alice", actor="admin") is True
    assert store.load_templates("alice") == []
    assert store.list_identities() == []
    assert store.verify_audit_chain()
    store.close()


def test_enrollment_requires_consent_and_cipher(tmp_path):
    store, _ = make_store(tmp_path)
    with pytest.raises(PermissionError):
        store.enroll_identity(
            "alice", np.ones(3), model_version="m1", actor="admin", consent_recorded=False
        )
    store2, _ = make_store(tmp_path / "sub", with_cipher=False)
    with pytest.raises(StorageError):
        store2.enroll_identity(
            "alice", np.ones(3), model_version="m1", actor="admin", consent_recorded=True
        )
    store.close()
    store2.close()


def test_cipher_rejects_malformed_payload():
    cipher = TemplateCipher(TemplateCipher.generate_key())
    for payload in (b'{"not": "a list"}', b"[]", b'["nan"]'):
        blob = cipher._fernet.encrypt(payload)
        with pytest.raises(StorageError):
            cipher.decrypt(blob)
    with pytest.raises(StorageError):
        cipher.decrypt(b"not-a-token")


def test_cipher_rejects_empty_and_nonfinite_embeddings():
    cipher = TemplateCipher(TemplateCipher.generate_key())
    for value in (np.array([]), np.array([np.nan]), np.array([np.inf])):
        with pytest.raises(StorageError):
            cipher.encrypt(value)


def test_enrollment_rejects_empty_embedding_and_keeps_old_templates_on_encrypt_error(tmp_path):
    store, cipher = make_store(tmp_path)
    old = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    store.enroll_identity("alice", old, model_version="m1", actor="admin", consent_recorded=True)
    with pytest.raises(ValueError):
        store.enroll_identity(
            "bob",
            np.zeros((1, 0), dtype=np.float32),
            model_version="m1",
            actor="admin",
            consent_recorded=True,
        )

    class FlakyCipher:
        def encrypt(self, embedding: np.ndarray) -> bytes:
            raise RuntimeError("encryption backend failed")

    original = store._cipher
    store._cipher = FlakyCipher()  # type: ignore[assignment]
    with pytest.raises(RuntimeError):
        store.enroll_identity(
            "alice",
            np.ones((2, 2), dtype=np.float32),
            model_version="m1",
            actor="admin",
            consent_recorded=True,
        )
    store._cipher = original
    loaded = store.load_templates("alice")
    assert len(loaded) == 2
    assert np.allclose(np.stack(loaded), old)
    assert cipher is not None
    store.close()


def test_partial_retention_dict_uses_defaults(tmp_path):
    store, _ = make_store(tmp_path)
    counts = store.purge(retention_days={"events": 30})
    assert counts == {"observations": 0, "decisions": 0, "anomalies": 0, "audit": 0}
    with pytest.raises(ValueError):
        store.purge(retention_days={"events": -1})
    store.close()


def test_failed_audit_insert_rolls_back_gallery_and_review_writes(tmp_path):
    store, _ = make_store(tmp_path)
    original = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    store.enroll_identity(
        "alice", original, model_version="m1", actor="admin", consent_recorded=True
    )
    store.insert_anomaly(
        {
            "event_id": "an-fail",
            "rule_id": "AN-01",
            "explanation": "test",
            "review_status": "pending",
        }
    )
    store._conn.execute(
        "CREATE TRIGGER fail_audit BEFORE INSERT ON audit_log "
        "BEGIN SELECT RAISE(ABORT, 'audit unavailable'); END;"
    )
    store._conn.commit()

    with pytest.raises(sqlite3.DatabaseError):
        store.enroll_identity(
            "alice",
            np.ones((2, 3), dtype=np.float32),
            model_version="m1",
            actor="admin",
            consent_recorded=True,
        )
    loaded = store.load_templates("alice")
    assert len(loaded) == 1
    assert np.allclose(loaded[0], original)

    with pytest.raises(sqlite3.DatabaseError):
        store.delete_identity("alice", actor="admin")
    assert [item["identity_id"] for item in store.list_identities()] == ["alice"]
    assert len(store.load_templates("alice")) == 1

    with pytest.raises(sqlite3.DatabaseError):
        store.add_review("an-fail", "confirm", actor="reviewer:reviewer")
    assert store.get_anomaly("an-fail")["review_status"] == "pending"
    assert store._conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
    assert store.verify_audit_chain()
    store.close()


def test_missing_key_env_raises(monkeypatch):
    monkeypatch.delenv("IDEM_TEMPLATE_KEY", raising=False)
    with pytest.raises(StorageError):
        TemplateCipher()


def test_review_is_audited(tmp_path):
    store, _ = make_store(tmp_path)
    store.insert_anomaly(
        {
            "event_id": "an-1",
            "rule_id": "AN-01",
            "severity": "high",
            "observation_ids": ["o1"],
            "source_ids": ["cam-01"],
            "identity_ids": ["p1"],
            "explanation": "test",
            "evidence": {},
            "review_status": "pending",
            "created_at": datetime.now(UTC).isoformat(),
        }
    )
    result = store.add_review("an-1", "confirm", actor="reviewer:reviewer", note="check")
    assert result.review_status == "reviewed_escalated"
    assert store.get_anomaly("an-1")["review_status"] == "reviewed_escalated"
    events = [row["event"] for row in store.audit_rows()]
    assert "review" in events
    assert store.verify_audit_chain()
    store.close()


def test_retention_purge_and_chain_still_verifies(tmp_path):
    store, _ = make_store(tmp_path)
    old = (datetime.now(UTC) - timedelta(days=400)).isoformat()
    store._conn.execute(
        "INSERT INTO observations (observation_id, source_id, timestamp_utc, record_json, "
        "created_at) VALUES ('old-obs', 'cam-01', ?, '{}', ?)",
        (old, old),
    )
    store._conn.execute(
        "INSERT INTO decisions (decision_id, source_id, primary_outcome, created_at) "
        "VALUES ('old-dec', 'cam-01', 'match', ?)",
        (old,),
    )
    store._conn.execute(
        "INSERT INTO anomalies (anomaly_id, rule_id, created_at) VALUES ('old-an', 'AN-01', ?)",
        (old,),
    )
    store._conn.commit()
    store.append_audit({"event": "old", "at": old})
    store._conn.execute("UPDATE audit_log SET created_at = ? WHERE seq = 1", (old,))
    store._conn.commit()
    store.append_audit({"event": "new"})
    counts = store.purge()
    assert counts["observations"] == 1
    assert counts["decisions"] == 1
    assert counts["anomalies"] == 1
    assert counts["audit"] == 1
    assert store.verify_audit_chain()
    store.close()


def test_db_path_is_directory_fails_cleanly(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        SqliteStore(tmp_path)
