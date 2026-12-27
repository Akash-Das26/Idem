"""FastAPI service with role-based tokens (source / reviewer / admin).

Tokens come from environment variables (never the repo):
  IDEM_SOURCE_TOKEN, IDEM_REVIEWER_TOKEN, IDEM_ADMIN_TOKEN
All admin and review actions are audit-logged. See docs/API.md.
"""

from __future__ import annotations

import hmac
import json
import math
import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal, cast

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator

from idem.api.signing import (
    HEADER_KEY_ID,
    HEADER_SIGNATURE,
    HEADER_TIMESTAMP,
    ReplayWindow,
    SignatureVerificationError,
    SourceSigningConfig,
    load_source_signing_config,
    verify_signed_request,
)
from idem.common.config import load_config, load_yaml
from idem.common.observation import Observation, validate_record
from idem.common.time import utcnow
from idem.storage.sqlite_store import ENV_KEY, SqliteStore, StorageError, TemplateCipher

SOURCE_TOKEN_ENV = "IDEM_SOURCE_TOKEN"
REVIEWER_TOKEN_ENV = "IDEM_REVIEWER_TOKEN"
ADMIN_TOKEN_ENV = "IDEM_ADMIN_TOKEN"
DB_PATH_ENV = "IDEM_DB_PATH"
MAX_OBSERVATION_BYTES = 1 << 20


class GalleryEnrollRequest(BaseModel):
    identity_id: str = Field(min_length=1, max_length=128)
    embeddings: list[list[float]] = Field(min_length=1)
    model_version: str = Field(min_length=1, max_length=128)
    consent_recorded: bool = False

    @field_validator("embeddings")
    @classmethod
    def _validate_embeddings(cls, value: list[list[float]]) -> list[list[float]]:
        dims = {len(vector) for vector in value}
        if 0 in dims:
            raise ValueError("each embedding must contain at least one value")
        if len(dims) != 1:
            raise ValueError("all embeddings must have the same dimension")
        if not all(math.isfinite(item) for vector in value for item in vector):
            raise ValueError("embeddings must be finite")
        return value


class ReviewRequest(BaseModel):
    action: Literal["confirm", "reject", "annotate"]
    note: str = ""


def _token_for(role: str) -> str | None:
    env = {"source": SOURCE_TOKEN_ENV, "reviewer": REVIEWER_TOKEN_ENV, "admin": ADMIN_TOKEN_ENV}
    return os.environ.get(env[role]) or None


def require_role(*roles: str) -> Callable[..., str]:
    def dependency(authorization: str | None = Header(default=None)) -> str:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        presented = authorization.split(" ", 1)[1].strip().encode("utf-8")
        for role in roles:
            expected = _token_for(role)
            if expected and hmac.compare_digest(presented, expected.encode("utf-8")):
                return role
        configured = [role for role in roles if _token_for(role)]
        if not configured:
            raise HTTPException(status_code=503, detail="service token is not configured")
        raise HTTPException(status_code=403, detail="token does not have the required role")

    return dependency


def create_app(store: SqliteStore | None = None) -> FastAPI:
    app = FastAPI(title="Idem API", version="0.1.0")
    cfg = load_config()
    signing = load_source_signing_config()

    if store is None:
        db_path = os.environ.get(DB_PATH_ENV) or cfg.resolve(cfg.paths.db_path)
        cipher = TemplateCipher() if os.environ.get(ENV_KEY) else None
        store = SqliteStore(db_path, cipher=cipher)
    app.state.store = store
    app.state.cfg = cfg
    app.state.source_signing = signing
    app.state.signature_replay = ReplayWindow(2.0 * signing.max_skew_s)

    def get_store() -> SqliteStore:
        return cast(SqliteStore, app.state.store)

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        s = get_store()
        return {
            "status": "ok",
            "time_utc": utcnow().isoformat(),
            "source_count": len(s.list_sources()),
            "audit_chain_ok": s.verify_audit_chain(),
        }

    @app.post("/v1/observations", status_code=201)
    async def submit_observation(
        request: Request,
        _role: str = Depends(require_role("source")),
    ) -> dict[str, Any]:
        body = await request.body()
        if len(body) > MAX_OBSERVATION_BYTES:
            raise HTTPException(status_code=413, detail="observation payload too large")
        signing_cfg = cast(SourceSigningConfig, app.state.source_signing)
        replay = cast(ReplayWindow, app.state.signature_replay)
        try:
            verify_signed_request(
                method=request.method,
                path=request.url.path,
                body=body,
                key_id=request.headers.get(HEADER_KEY_ID),
                timestamp=request.headers.get(HEADER_TIMESTAMP),
                signature=request.headers.get(HEADER_SIGNATURE),
                config=signing_cfg,
                replay=replay,
            )
        except SignatureVerificationError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=422, detail="invalid JSON body") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="observation must be a JSON object")
        errors = validate_record(payload)
        if errors:
            raise HTTPException(status_code=422, detail={"schema_errors": errors[:10]})
        try:
            observation = Observation.model_validate(payload)
        except Exception as exc:  # noqa: BLE001 - client validation error
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        record = observation.model_dump(mode="json", exclude_none=True)
        s = get_store()
        s.upsert_source(
            observation.source_id,
            observation.source_type,
            observation.location_context.zone if observation.location_context else None,
        )
        s.insert_observation(record)
        return {
            "accepted": True,
            "observation_id": observation.observation_id,
            "quality_state": observation.quality.state,
            "model_version": observation.model_version,
        }

    @app.get("/v1/decisions")
    def list_decisions(
        source: str | None = Query(default=None),
        state: str | None = Query(default=None),
        since: str | None = Query(default=None),
        _role: str = Depends(require_role("reviewer")),
    ) -> dict[str, Any]:
        if state is not None and state not in (
            "match",
            "no_match",
            "uncertain",
            "insufficient_quality",
        ):
            raise HTTPException(status_code=422, detail="invalid state")
        since_utc: str | None = None
        if since is not None:
            try:
                parsed = datetime.fromisoformat(since.replace("Z", "+00:00"))
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="invalid since timestamp") from exc
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            since_utc = parsed.astimezone(UTC).isoformat()
        items = get_store().list_decisions(source=source, state=state, since=since_utc)
        return {"count": len(items), "decisions": items}

    @app.get("/v1/anomalies")
    def list_anomalies(
        status: str | None = Query(default=None),
        _role: str = Depends(require_role("reviewer")),
    ) -> dict[str, Any]:
        if status is not None and status not in (
            "pending",
            "reviewed_no_action",
            "reviewed_escalated",
        ):
            raise HTTPException(status_code=422, detail="invalid review status")
        items = get_store().list_anomalies(status=status)
        return {"count": len(items), "anomalies": items}

    @app.post("/v1/review/{anomaly_id}")
    def review_anomaly(
        anomaly_id: str,
        request: ReviewRequest,
        _role: str = Depends(require_role("reviewer")),
    ) -> dict[str, Any]:
        s = get_store()
        try:
            result = s.add_review(
                anomaly_id, request.action, actor=f"reviewer:{_role}", note=request.note
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="anomaly not found") from exc
        return {
            "review_id": result.review_id,
            "target_id": result.target_id,
            "action": result.action,
            "review_status": result.review_status,
            "actor": result.actor,
        }

    @app.post("/v1/gallery/identities", status_code=201)
    def enroll_identity(
        request: GalleryEnrollRequest,
        _role: str = Depends(require_role("admin")),
    ) -> dict[str, Any]:
        if not request.consent_recorded:
            raise HTTPException(
                status_code=403,
                detail="enrollment refused: consent_recorded must be true",
            )
        s = get_store()
        actor = f"admin:{_role}"
        try:
            s.enroll_identity(
                request.identity_id,
                _as_array(request.embeddings),
                model_version=request.model_version,
                actor=actor,
                consent_recorded=request.consent_recorded,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except StorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "enrolled": True,
            "identity_id": request.identity_id,
            "templates": len(request.embeddings),
        }

    @app.delete("/v1/gallery/identities/{identity_id}")
    def delete_identity(
        identity_id: str,
        _role: str = Depends(require_role("admin")),
    ) -> dict[str, Any]:
        deleted = get_store().delete_identity(identity_id, actor=f"admin:{_role}")
        if not deleted:
            raise HTTPException(status_code=404, detail="identity not found")
        return {"deleted": True, "identity_id": identity_id}

    @app.get("/v1/models")
    def list_models(
        _role: str = Depends(require_role("reviewer")),
    ) -> dict[str, Any]:
        s = get_store()
        try:
            active = load_yaml(cfg.resolve("configs/model_versions.yaml"))
        except Exception:  # noqa: BLE001 - config file is optional for the endpoint
            active = {}
        return {
            "config_version": cfg.version,
            "active": active,
            "registered_models": s.list_models(),
            "threshold_versions": s.list_threshold_versions(),
        }

    return app


def _as_array(embeddings: list[list[float]]) -> Any:
    import numpy as np

    return np.asarray(embeddings, dtype=np.float32)


def main() -> None:
    import uvicorn

    uvicorn.run("idem.api.app:create_app", factory=True, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
