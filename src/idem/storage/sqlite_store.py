"""SQLite (WAL) persistence with encrypted templates, audit chain and retention purge.

Templates are encrypted at rest with Fernet. The key comes from the environment
variable IDEM_TEMPLATE_KEY (never from the repository). Audit rows are appended
with a SHA256 hash chain (see storage/audit.py).
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

from idem.common.time import utcnow
from idem.storage.audit import GENESIS_HASH, canonical_json, compute_row_hash, verify_chain

ENV_KEY = "IDEM_TEMPLATE_KEY"


class StorageError(RuntimeError):
    pass


class TemplateCipher:
    def __init__(self, key: str | bytes | None = None, env_var: str = ENV_KEY) -> None:
        raw = key if key is not None else os.environ.get(env_var)
        if not raw:
            raise StorageError(
                f"missing template encryption key: set environment variable {env_var}"
            )
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        try:
            self._fernet = Fernet(raw)
        except Exception as exc:  # noqa: BLE001 - invalid key must fail clearly
            raise StorageError("invalid Fernet key") from exc

    @staticmethod
    def generate_key() -> str:
        return Fernet.generate_key().decode("ascii")

    def encrypt(self, embedding: np.ndarray) -> bytes:
        arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise StorageError("template must be a non-empty finite embedding")
        payload = canonical_json([float(v) for v in arr]).encode("utf-8")
        return self._fernet.encrypt(payload)

    def decrypt(self, blob: bytes) -> np.ndarray:
        try:
            plain = self._fernet.decrypt(blob)
            values = json.loads(plain.decode("utf-8"))
            if not isinstance(values, list) or not values:
                raise StorageError("template payload is not a non-empty list")
            arr = np.asarray(values, dtype=np.float32)
        except StorageError:
            raise
        except (
            InvalidToken,
            UnicodeDecodeError,
            json.JSONDecodeError,
            TypeError,
            ValueError,
        ) as exc:
            raise StorageError("template decryption failed") from exc
        if arr.ndim != 1 or not np.all(np.isfinite(arr)):
            raise StorageError("template payload must be a finite 1-D embedding")
        return arr


SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    source_type TEXT,
    zone TEXT,
    profile TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS observations (
    observation_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    source_type TEXT,
    timestamp_utc TEXT NOT NULL,
    quality_state TEXT,
    quality_score REAL,
    model_version TEXT,
    is_stub INTEGER,
    data_origin TEXT,
    record_json TEXT NOT NULL,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_observations_source_time
    ON observations(source_id, timestamp_utc);
CREATE TABLE IF NOT EXISTS decisions (
    decision_id TEXT PRIMARY KEY,
    observation_id TEXT,
    track_id TEXT,
    source_id TEXT,
    primary_outcome TEXT,
    reason_code TEXT,
    candidate_identity_id TEXT,
    top_score REAL,
    second_score REAL,
    margin_observed REAL,
    threshold_version TEXT,
    model_version TEXT,
    quality_warning INTEGER,
    review_required INTEGER,
    record_json TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_decisions_source_state ON decisions(source_id, primary_outcome);
CREATE TABLE IF NOT EXISTS anomalies (
    anomaly_id TEXT PRIMARY KEY,
    rule_id TEXT,
    severity TEXT,
    observation_ids TEXT,
    source_ids TEXT,
    identity_ids TEXT,
    explanation TEXT,
    evidence_json TEXT,
    review_status TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_anomalies_status ON anomalies(review_status);
CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY,
    target_type TEXT,
    target_id TEXT,
    action TEXT,
    actor TEXT,
    note TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS gallery_identities (
    identity_id TEXT PRIMARY KEY,
    model_version TEXT,
    consent_recorded INTEGER,
    enrolled_by TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS gallery_templates (
    template_id TEXT PRIMARY KEY,
    identity_id TEXT NOT NULL,
    template_blob BLOB NOT NULL,
    model_version TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_templates_identity ON gallery_templates(identity_id);
CREATE TABLE IF NOT EXISTS audit_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    row_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    row_hash TEXT NOT NULL,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS model_registry (
    model_version TEXT PRIMARY KEY,
    name TEXT,
    sha256 TEXT,
    license TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS threshold_versions (
    calibration_id TEXT PRIMARY KEY,
    threshold REAL,
    margin REAL,
    target_fmr REAL,
    dataset_hash TEXT,
    split_hash TEXT,
    created_at TEXT
);
"""


@dataclass(frozen=True)
class ReviewResult:
    review_id: str
    target_id: str
    action: str
    review_status: str
    actor: str


class SqliteStore:
    def __init__(self, path: str | Path, cipher: TemplateCipher | None = None) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        self._cipher = cipher

    def close(self) -> None:
        self._conn.close()

    # ---------------------------------------------------------------- audit
    def _append_audit_row(self, event: dict[str, Any]) -> dict[str, Any]:
        """Insert one audit row inside the caller's transaction (no commit)."""
        row = self._conn.execute(
            "SELECT row_hash FROM audit_log ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        prev_hash = row["row_hash"] if row else GENESIS_HASH
        row_hash = compute_row_hash(prev_hash, event)
        self._conn.execute(
            "INSERT INTO audit_log (row_json, prev_hash, row_hash, created_at) VALUES (?, ?, ?, ?)",
            (canonical_json(event), prev_hash, row_hash, utcnow().isoformat()),
        )
        return {"prev_hash": prev_hash, "row_hash": row_hash}

    def append_audit(self, event: dict[str, Any]) -> dict[str, Any]:
        result = self._append_audit_row(event)
        self._conn.commit()
        return result

    def audit_rows(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM audit_log ORDER BY seq ASC").fetchall()
        result = []
        for row in rows:
            body = json.loads(row["row_json"])
            body["prev_hash"] = row["prev_hash"]
            body["row_hash"] = row["row_hash"]
            body["seq"] = row["seq"]
            result.append(body)
        return result

    def verify_audit_chain(self) -> bool:
        rows = self.audit_rows()
        # verify_chain excludes seq from the hash body, as appended.
        return verify_chain(rows)

    # --------------------------------------------------------- sources/health
    def upsert_source(
        self, source_id: str, source_type: str, zone: str | None, profile: str = "camera"
    ) -> None:
        self._conn.execute(
            "INSERT INTO sources (source_id, source_type, zone, profile, updated_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(source_id) DO UPDATE SET "
            "source_type=excluded.source_type, zone=excluded.zone, profile=excluded.profile, "
            "updated_at=excluded.updated_at",
            (source_id, source_type, zone, profile, utcnow().isoformat()),
        )
        self._conn.commit()

    def list_sources(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM sources ORDER BY source_id").fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------ observations
    def insert_observation(self, record: dict[str, Any]) -> None:
        quality = record.get("quality", {})
        provenance = record.get("provenance", {})
        self._conn.execute(
            "INSERT OR REPLACE INTO observations (observation_id, source_id, source_type, "
            "timestamp_utc, quality_state, quality_score, model_version, is_stub, data_origin, "
            "record_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record["observation_id"],
                record["source_id"],
                record.get("source_type"),
                record["timestamp"],
                quality.get("state"),
                quality.get("score"),
                record.get("model_version"),
                1 if provenance.get("is_stub") else 0,
                provenance.get("data_origin"),
                canonical_json(record),
                utcnow().isoformat(),
            ),
        )
        self._conn.commit()

    # --------------------------------------------------------------- decisions
    def insert_decision(self, record: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO decisions (decision_id, observation_id, track_id, source_id, "
            "primary_outcome, reason_code, candidate_identity_id, top_score, second_score, "
            "margin_observed, threshold_version, model_version, quality_warning, "
            "review_required, record_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record["decision_id"],
                record.get("observation_id"),
                record.get("track_id"),
                record.get("source_id"),
                record.get("primary_outcome"),
                record.get("reason_code"),
                record.get("candidate_identity_id"),
                record.get("top_score"),
                record.get("second_score"),
                record.get("margin_observed"),
                record.get("threshold_version"),
                record.get("model_version"),
                1 if record.get("quality_warning") else 0,
                1 if record.get("review_required") else 0,
                canonical_json(record),
                record.get("created_at") or utcnow().isoformat(),
            ),
        )
        self._conn.commit()

    def list_decisions(
        self, *, source: str | None = None, state: str | None = None, since: str | None = None
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if source:
            clauses.append("source_id = ?")
            params.append(source)
        if state:
            clauses.append("primary_outcome = ?")
            params.append(state)
        if since:
            clauses.append("created_at >= ?")
            params.append(since)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT record_json FROM decisions {where} ORDER BY created_at ASC"  # nosec B608 - fixed clauses, bound params
        rows = self._conn.execute(query, params).fetchall()
        return [json.loads(row["record_json"]) for row in rows]

    # ---------------------------------------------------------------- anomalies
    def insert_anomaly(self, record: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO anomalies (anomaly_id, rule_id, severity, observation_ids, "
            "source_ids, identity_ids, explanation, evidence_json, review_status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record["event_id"],
                record["rule_id"],
                record.get("severity"),
                canonical_json(record.get("observation_ids", [])),
                canonical_json(record.get("source_ids", [])),
                canonical_json(record.get("identity_ids", [])),
                record.get("explanation"),
                canonical_json(record.get("evidence", {})),
                record.get("review_status", "pending"),
                record.get("created_at") or utcnow().isoformat(),
            ),
        )
        self._conn.commit()

    def list_anomalies(self, *, status: str | None = None) -> list[dict[str, Any]]:
        if status:
            rows = self._conn.execute(
                "SELECT * FROM anomalies WHERE review_status = ? ORDER BY created_at ASC",
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM anomalies ORDER BY created_at ASC").fetchall()
        out = []
        for row in rows:
            out.append(
                {
                    "anomaly_id": row["anomaly_id"],
                    "event_id": row["anomaly_id"],
                    "rule_id": row["rule_id"],
                    "severity": row["severity"],
                    "observation_ids": json.loads(row["observation_ids"]),
                    "source_ids": json.loads(row["source_ids"]),
                    "identity_ids": json.loads(row["identity_ids"]),
                    "explanation": row["explanation"],
                    "evidence": json.loads(row["evidence_json"]),
                    "review_status": row["review_status"],
                    "created_at": row["created_at"],
                    "is_anomaly_proof": False,
                }
            )
        return out

    def get_anomaly(self, anomaly_id: str) -> dict[str, Any] | None:
        for anomaly in self.list_anomalies():
            if anomaly["anomaly_id"] == anomaly_id:
                return anomaly
        return None

    def add_review(self, anomaly_id: str, action: str, actor: str, note: str = "") -> ReviewResult:
        if action not in ("confirm", "reject", "annotate"):
            raise ValueError("action must be confirm, reject or annotate")
        anomaly = self.get_anomaly(anomaly_id)
        if anomaly is None:
            raise KeyError(anomaly_id)
        status_map = {
            "confirm": "reviewed_escalated",
            "reject": "reviewed_no_action",
            "annotate": anomaly["review_status"],
        }
        new_status = status_map[action]
        review_id = str(uuid.uuid4())
        now = utcnow().isoformat()
        try:
            self._conn.execute(
                "INSERT INTO reviews (review_id, target_type, target_id, action, actor, note, "
                "created_at) VALUES (?, 'anomaly', ?, ?, ?, ?, ?)",
                (review_id, anomaly_id, action, actor, note, now),
            )
            self._conn.execute(
                "UPDATE anomalies SET review_status = ? WHERE anomaly_id = ?",
                (new_status, anomaly_id),
            )
            self._append_audit_row(
                {
                    "event": "review",
                    "target_type": "anomaly",
                    "target_id": anomaly_id,
                    "action": action,
                    "actor": actor,
                    "note": note,
                    "at": now,
                }
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return ReviewResult(
            review_id=review_id,
            target_id=anomaly_id,
            action=action,
            review_status=new_status,
            actor=actor,
        )

    # ----------------------------------------------------------------- gallery
    def enroll_identity(
        self,
        identity_id: str,
        embeddings: np.ndarray,
        *,
        model_version: str,
        actor: str,
        consent_recorded: bool,
    ) -> None:
        if not consent_recorded:
            raise PermissionError("enrollment refused: consent_recorded must be true")
        if not actor:
            raise PermissionError("enrollment refused: actor is required")
        if self._cipher is None:
            raise StorageError("template cipher not configured")
        if not identity_id or not identity_id.strip():
            raise ValueError("identity_id must be non-empty")
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("embeddings must be a non-empty finite (N, dim) array")
        existing = self._conn.execute(
            "SELECT model_version FROM gallery_identities WHERE identity_id = ?", (identity_id,)
        ).fetchone()
        if existing is not None and existing["model_version"] != model_version:
            raise ValueError(
                "model version change requires re-enrollment or deletion of the stale identity"
            )
        # Encrypt before touching the database so an encryption failure cannot leave
        # a partially replaced template set or an open transaction.
        encrypted = [self._cipher.encrypt(embedding) for embedding in arr]
        now = utcnow().isoformat()
        try:
            if existing is None:
                self._conn.execute(
                    "INSERT INTO gallery_identities (identity_id, model_version, consent_recorded, "
                    "enrolled_by, created_at) VALUES (?, ?, 1, ?, ?)",
                    (identity_id, model_version, actor, now),
                )
            else:
                self._conn.execute(
                    "DELETE FROM gallery_templates WHERE identity_id = ?", (identity_id,)
                )
            for blob in encrypted:
                self._conn.execute(
                    "INSERT INTO gallery_templates (template_id, identity_id, template_blob, "
                    "model_version, created_at) VALUES (?, ?, ?, ?, ?)",
                    (
                        str(uuid.uuid4()),
                        identity_id,
                        blob,
                        model_version,
                        now,
                    ),
                )
            self._append_audit_row(
                {
                    "event": "gallery_enroll",
                    "identity_id": identity_id,
                    "actor": actor,
                    "templates": int(arr.shape[0]),
                    "at": now,
                }
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def delete_identity(self, identity_id: str, actor: str) -> bool:
        if not actor:
            raise PermissionError("delete refused: actor is required")
        existing = self._conn.execute(
            "SELECT 1 FROM gallery_identities WHERE identity_id = ?", (identity_id,)
        ).fetchone()
        try:
            cur = self._conn.execute(
                "DELETE FROM gallery_templates WHERE identity_id = ?", (identity_id,)
            )
            templates_deleted = cur.rowcount
            self._conn.execute(
                "DELETE FROM gallery_identities WHERE identity_id = ?", (identity_id,)
            )
            self._append_audit_row(
                {
                    "event": "gallery_delete",
                    "identity_id": identity_id,
                    "actor": actor,
                    "templates_deleted": templates_deleted,
                    "at": utcnow().isoformat(),
                }
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return existing is not None or templates_deleted > 0

    def load_templates(self, identity_id: str) -> list[np.ndarray]:
        if self._cipher is None:
            raise StorageError("template cipher not configured")
        rows = self._conn.execute(
            "SELECT template_blob FROM gallery_templates WHERE identity_id = ?", (identity_id,)
        ).fetchall()
        return [self._cipher.decrypt(row["template_blob"]) for row in rows]

    def list_identities(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT identity_id, model_version, consent_recorded, enrolled_by, created_at "
            "FROM gallery_identities ORDER BY identity_id"
        ).fetchall()
        return [dict(row) for row in rows]

    # ---------------------------------------------------------- models/classes
    def register_model(self, model_version: str, name: str, sha256: str, license: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO model_registry (model_version, name, sha256, license, "
            "created_at) VALUES (?, ?, ?, ?, ?)",
            (model_version, name, sha256, license, utcnow().isoformat()),
        )
        self._conn.commit()

    def list_models(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM model_registry ORDER BY model_version").fetchall()
        return [dict(row) for row in rows]

    def register_threshold_version(
        self,
        calibration_id: str,
        threshold: float,
        margin: float,
        target_fmr: float | None,
        dataset_hash: str,
        split_hash: str | None,
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO threshold_versions (calibration_id, threshold, margin, "
            "target_fmr, dataset_hash, split_hash, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                calibration_id,
                threshold,
                margin,
                target_fmr,
                dataset_hash,
                split_hash,
                utcnow().isoformat(),
            ),
        )
        self._conn.commit()

    def list_threshold_versions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM threshold_versions ORDER BY created_at").fetchall()
        return [dict(row) for row in rows]

    # ---------------------------------------------------------------- retention
    def purge(
        self, now: datetime | None = None, retention_days: dict[str, int] | None = None
    ) -> dict[str, int]:
        now = now or utcnow()
        days = {"events": 30, "anomalies": 90, "audit": 365, **(retention_days or {})}
        for key in ("events", "anomalies", "audit"):
            value = days[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"retention days for {key} must be a non-negative integer")
        event_cutoff = (now - timedelta(days=days["events"])).isoformat()
        anomaly_cutoff = (now - timedelta(days=days["anomalies"])).isoformat()
        audit_cutoff = (now - timedelta(days=days["audit"])).isoformat()
        counts: dict[str, int] = {}
        counts["observations"] = self._conn.execute(
            "DELETE FROM observations WHERE created_at < ?", (event_cutoff,)
        ).rowcount
        counts["decisions"] = self._conn.execute(
            "DELETE FROM decisions WHERE created_at < ?", (event_cutoff,)
        ).rowcount
        counts["anomalies"] = self._conn.execute(
            "DELETE FROM anomalies WHERE created_at < ?", (anomaly_cutoff,)
        ).rowcount
        counts["audit"] = self._conn.execute(
            "DELETE FROM audit_log WHERE created_at < ?", (audit_cutoff,)
        ).rowcount
        self._conn.commit()
        return counts

    def execute_many(self, sql: str, params: Iterable[tuple[Any, ...]]) -> None:
        self._conn.executemany(sql, params)
        self._conn.commit()
