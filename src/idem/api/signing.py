"""HMAC signing for source observation payloads (threat T-07).

Source nodes sign the exact request body with a shared secret and send:
  X-Idem-Key-Id:    key identifier
  X-Idem-Timestamp: RFC 3339 timestamp (timezone-aware)
  X-Idem-Signature: lowercase hex HMAC-SHA256

Signed message bytes: METHOD + "\\n" + PATH + "\\n" + TIMESTAMP + "\\n" + BODY.

Keys come from the environment as a JSON object mapping key id to secret:
  IDEM_SOURCE_SIGNING_KEYS={"k2026a":"<at least 32 characters>","k2025b":"..."}
Multiple keys are accepted at once for rotation. Unknown, stale, replayed or
badly signed requests fail closed. See docs/15_source_signing_and_tls.md.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from idem.common.time import utcnow

ENV_SIGNING_KEYS = "IDEM_SOURCE_SIGNING_KEYS"
ENV_SIGNING_MAX_SKEW_S = "IDEM_SOURCE_SIGNING_MAX_SKEW_S"
DEFAULT_MAX_SKEW_S = 300.0
MAX_MAX_SKEW_S = 86400.0

HEADER_KEY_ID = "X-Idem-Key-Id"
HEADER_TIMESTAMP = "X-Idem-Timestamp"
HEADER_SIGNATURE = "X-Idem-Signature"

KEY_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
SIGNATURE_PATTERN = re.compile(r"^[0-9a-f]{64}$")
MIN_SECRET_LENGTH = 32


class SigningError(ValueError):
    """Invalid or missing signing configuration."""


class SignatureVerificationError(ValueError):
    """A source request signature is missing, invalid, stale or replayed."""


@dataclass(frozen=True)
class SourceSigningConfig:
    keys: Mapping[str, str]
    max_skew_s: float


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SigningError(f"duplicate signing key id: {key}")
        result[key] = value
    return result


def parse_signing_keys(raw: str | None) -> dict[str, str]:
    """Parse and validate the JSON key map from IDEM_SOURCE_SIGNING_KEYS."""
    if raw is None or not raw.strip():
        raise SigningError(f"{ENV_SIGNING_KEYS} is required and must contain at least one key")
    try:
        parsed = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except SigningError:
        raise
    except json.JSONDecodeError as exc:
        raise SigningError(f"{ENV_SIGNING_KEYS} must be a JSON object: {exc.msg}") from exc
    if not isinstance(parsed, dict) or not parsed:
        raise SigningError(
            f"{ENV_SIGNING_KEYS} must be a non-empty JSON object of key id to secret"
        )
    keys: dict[str, str] = {}
    for key_id, secret in parsed.items():
        if not isinstance(key_id, str) or not KEY_ID_PATTERN.fullmatch(key_id):
            raise SigningError(f"invalid signing key id: {key_id!r}")
        if not isinstance(secret, str) or len(secret) < MIN_SECRET_LENGTH:
            raise SigningError(
                f"signing secret for key {key_id!r} must be at least {MIN_SECRET_LENGTH} characters"
            )
        if not secret.strip():
            raise SigningError(f"signing secret for key {key_id!r} must not be blank")
        keys[key_id] = secret
    return keys


def parse_max_skew(raw: str | None) -> float:
    """Parse IDEM_SOURCE_SIGNING_MAX_SKEW_S; default is 300 seconds."""
    if raw is None or not raw.strip():
        return DEFAULT_MAX_SKEW_S
    try:
        value = float(raw)
    except ValueError as exc:
        raise SigningError(f"{ENV_SIGNING_MAX_SKEW_S} must be a number of seconds") from exc
    if not math.isfinite(value) or value <= 0 or value > MAX_MAX_SKEW_S:
        raise SigningError(
            f"{ENV_SIGNING_MAX_SKEW_S} must be greater than 0 and at most {MAX_MAX_SKEW_S:g}"
        )
    return value


def load_source_signing_config(env: Mapping[str, str] | None = None) -> SourceSigningConfig:
    source = os.environ if env is None else env
    keys = parse_signing_keys(source.get(ENV_SIGNING_KEYS))
    max_skew = parse_max_skew(source.get(ENV_SIGNING_MAX_SKEW_S))
    return SourceSigningConfig(keys=keys, max_skew_s=max_skew)


def format_timestamp(value: datetime | None = None) -> str:
    """RFC 3339 UTC timestamp used in X-Idem-Timestamp."""
    moment = value or utcnow()
    if moment.tzinfo is None:
        raise ValueError("signature timestamp must be timezone-aware")
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def signing_message(*, method: str, path: str, timestamp: str, body: bytes) -> bytes:
    return (
        method.upper().encode("utf-8")
        + b"\n"
        + path.encode("utf-8")
        + b"\n"
        + timestamp.encode("utf-8")
        + b"\n"
        + body
    )


def compute_signature(secret: str, message: bytes) -> str:
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def sign_observation_body(
    body: bytes,
    *,
    key_id: str,
    secret: str,
    timestamp: datetime | str | None = None,
    method: str = "POST",
    path: str = "/v1/observations",
) -> dict[str, str]:
    """Build the three signing headers for one observation request body."""
    if not KEY_ID_PATTERN.fullmatch(key_id):
        raise SigningError(f"invalid signing key id: {key_id!r}")
    if len(secret) < MIN_SECRET_LENGTH:
        raise SigningError(f"signing secret must be at least {MIN_SECRET_LENGTH} characters")
    if isinstance(timestamp, datetime):
        stamp = format_timestamp(timestamp)
    elif isinstance(timestamp, str):
        _parse_timestamp(timestamp)
        stamp = timestamp
    else:
        stamp = format_timestamp()
    message = signing_message(method=method, path=path, timestamp=stamp, body=body)
    return {
        HEADER_KEY_ID: key_id,
        HEADER_TIMESTAMP: stamp,
        HEADER_SIGNATURE: compute_signature(secret, message),
    }


class ReplayWindow:
    """In-memory TTL set of accepted signatures (one server process)."""

    def __init__(self, ttl_s: float) -> None:
        if not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError("replay window ttl must be greater than 0")
        self.ttl_s = float(ttl_s)
        self._seen: dict[str, datetime] = {}
        self._lock = threading.Lock()

    def check_and_record(self, token: str, now: datetime) -> bool:
        """Return True when the token is new; False when it was already seen."""
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        now_utc = now.astimezone(UTC)
        with self._lock:
            self._seen = {key: expiry for key, expiry in self._seen.items() if expiry > now_utc}
            if token in self._seen:
                return False
            self._seen[token] = now_utc + timedelta(seconds=self.ttl_s)
            return True


def _parse_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SignatureVerificationError("invalid signature timestamp") from exc
    if parsed.tzinfo is None:
        raise SignatureVerificationError("signature timestamp must include a timezone")
    return parsed.astimezone(UTC)


def verify_signed_request(
    *,
    method: str,
    path: str,
    body: bytes,
    key_id: str | None,
    timestamp: str | None,
    signature: str | None,
    config: SourceSigningConfig,
    replay: ReplayWindow | None = None,
    now: datetime | None = None,
) -> str:
    """Verify one signed request; return the verified key id or raise."""
    if not key_id or not timestamp or not signature:
        raise SignatureVerificationError("missing source signature headers")
    secret = config.keys.get(key_id)
    if secret is None:
        raise SignatureVerificationError("unknown signing key id")
    parsed = _parse_timestamp(timestamp)
    current = (now or utcnow()).astimezone(UTC)
    if abs((current - parsed).total_seconds()) > config.max_skew_s:
        raise SignatureVerificationError("signature timestamp outside the allowed window")
    if not SIGNATURE_PATTERN.fullmatch(signature):
        raise SignatureVerificationError("invalid signature format")
    message = signing_message(method=method, path=path, timestamp=timestamp, body=body)
    expected = compute_signature(secret, message)
    if not hmac.compare_digest(expected, signature):
        raise SignatureVerificationError("invalid signature")
    if replay is not None and not replay.check_and_record(f"{key_id}:{signature}", current):
        raise SignatureVerificationError("replayed request")
    return key_id
