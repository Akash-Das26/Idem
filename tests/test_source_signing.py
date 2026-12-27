"""Tests for source payload signing, rotation and replay protection (T-07)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from idem.api.signing import (
    DEFAULT_MAX_SKEW_S,
    ENV_SIGNING_KEYS,
    ENV_SIGNING_MAX_SKEW_S,
    HEADER_KEY_ID,
    HEADER_SIGNATURE,
    HEADER_TIMESTAMP,
    ReplayWindow,
    SignatureVerificationError,
    SigningError,
    SourceSigningConfig,
    load_source_signing_config,
    parse_max_skew,
    parse_signing_keys,
    sign_observation_body,
    verify_signed_request,
)

KEY_ID = "k2026a"
SECRET = "secret-0123456789abcdef0123456789abcdef"
BODY = b'{"observation_id":"obs-1"}'


def config(**keys: str) -> SourceSigningConfig:
    return SourceSigningConfig(keys=keys or {KEY_ID: SECRET}, max_skew_s=60.0)


def signed(
    secret: str = SECRET, body: bytes = BODY, moment: datetime | None = None
) -> dict[str, str]:
    return sign_observation_body(body, key_id=KEY_ID, secret=secret, timestamp=moment)


def verify(
    headers: dict[str, str],
    *,
    body: bytes = BODY,
    signing_config: SourceSigningConfig | None = None,
    replay: ReplayWindow | None = None,
    now: datetime | None = None,
) -> str:
    return verify_signed_request(
        method="POST",
        path="/v1/observations",
        body=body,
        key_id=headers.get(HEADER_KEY_ID),
        timestamp=headers.get(HEADER_TIMESTAMP),
        signature=headers.get(HEADER_SIGNATURE),
        config=signing_config or config(),
        replay=replay,
        now=now,
    )


def test_sign_and_verify_roundtrip() -> None:
    headers = signed()
    assert verify(headers) == KEY_ID


def test_tampered_body_is_rejected() -> None:
    headers = signed()
    with pytest.raises(SignatureVerificationError, match="invalid signature"):
        verify(headers, body=b'{"observation_id":"obs-2"}')


def test_wrong_secret_or_key_id_is_rejected() -> None:
    with pytest.raises(SignatureVerificationError, match="invalid signature"):
        verify(signed("another-secret-0123456789abcdef0123"))
    headers = signed()
    headers[HEADER_KEY_ID] = "unknown-key"
    with pytest.raises(SignatureVerificationError, match="unknown signing key"):
        verify(headers)


def test_missing_headers_are_rejected() -> None:
    with pytest.raises(SignatureVerificationError, match="missing"):
        verify({HEADER_KEY_ID: KEY_ID})


def test_malformed_signature_and_timestamp_are_rejected() -> None:
    headers = signed()
    headers[HEADER_SIGNATURE] = "not-hex"
    with pytest.raises(SignatureVerificationError, match="invalid signature format"):
        verify(headers)
    headers = signed()
    headers[HEADER_TIMESTAMP] = "2026-12-27T10:00:00"
    with pytest.raises(SignatureVerificationError, match="timezone"):
        verify(headers)
    headers[HEADER_TIMESTAMP] = "yesterday"
    with pytest.raises(SignatureVerificationError, match="invalid signature timestamp"):
        verify(headers)


def test_stale_or_future_timestamp_is_rejected() -> None:
    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    stale = signed(moment=now - timedelta(seconds=61))
    with pytest.raises(SignatureVerificationError, match="window"):
        verify(stale, now=now)
    future = signed(moment=now + timedelta(seconds=61))
    with pytest.raises(SignatureVerificationError, match="window"):
        verify(future, now=now)
    fresh = signed(moment=now)
    assert verify(fresh, now=now) == KEY_ID


def test_replayed_request_is_rejected() -> None:
    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    headers = signed(moment=now)
    replay = ReplayWindow(ttl_s=120)
    assert verify(headers, replay=replay, now=now) == KEY_ID
    with pytest.raises(SignatureVerificationError, match="replayed"):
        verify(headers, replay=replay, now=now)
    # Different request body gets a different signature and is accepted.
    other = signed(body=b'{"observation_id":"obs-2"}', moment=now)
    assert verify(other, body=b'{"observation_id":"obs-2"}', replay=replay, now=now) == KEY_ID


def test_replay_window_expires_old_entries() -> None:
    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    window = ReplayWindow(ttl_s=60)
    assert window.check_and_record("token-1", now)
    assert not window.check_and_record("token-1", now + timedelta(seconds=30))
    assert window.check_and_record("token-1", now + timedelta(seconds=61))
    with pytest.raises(ValueError):
        ReplayWindow(ttl_s=0)
    with pytest.raises(ValueError):
        window.check_and_record("token-2", datetime(2026, 12, 27, 12, 0))


def test_key_rotation_accepts_old_and_new_keys_until_removed() -> None:
    old_secret = "old-secret-0123456789abcdef0123456"
    new_secret = "new-secret-0123456789abcdef0123456"
    rotating = SourceSigningConfig(keys={"k-old": old_secret, "k-new": new_secret}, max_skew_s=60.0)
    old_headers = sign_observation_body(BODY, key_id="k-old", secret=old_secret)
    new_headers = sign_observation_body(BODY, key_id="k-new", secret=new_secret)
    assert verify(old_headers, signing_config=rotating) == "k-old"
    assert verify(new_headers, signing_config=rotating) == "k-new"
    # After the grace period remove the old key: old signatures fail, new still work.
    rotated = SourceSigningConfig(keys={"k-new": new_secret}, max_skew_s=60.0)
    with pytest.raises(SignatureVerificationError, match="unknown signing key"):
        verify(old_headers, signing_config=rotated)
    assert verify(new_headers, signing_config=rotated) == "k-new"


def test_signing_config_env_parsing() -> None:
    raw = json.dumps({"k1": SECRET, "k2": SECRET + "-two"})
    parsed = parse_signing_keys(raw)
    assert set(parsed) == {"k1", "k2"}
    loaded = load_source_signing_config({ENV_SIGNING_KEYS: raw, ENV_SIGNING_MAX_SKEW_S: "45"})
    assert loaded.max_skew_s == 45.0
    assert load_source_signing_config({ENV_SIGNING_KEYS: raw}).max_skew_s == DEFAULT_MAX_SKEW_S


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "not json",
        "[]",
        "{}",
        json.dumps({"bad key": SECRET}),
        json.dumps({"k1": "too-short"}),
        json.dumps({"k1": " " * 40}),
        '{"k1": "' + SECRET + '", "k1": "' + SECRET + '"}',
    ],
)
def test_invalid_signing_keys_fail_closed(raw: str) -> None:
    with pytest.raises(SigningError):
        parse_signing_keys(raw)


@pytest.mark.parametrize("raw", ["abc", "0", "-5", "nan", "inf", "1e9"])
def test_invalid_max_skew_fails_closed(raw: str) -> None:
    with pytest.raises(SigningError):
        parse_max_skew(raw)


def test_missing_signing_keys_env_is_rejected() -> None:
    with pytest.raises(SigningError, match=ENV_SIGNING_KEYS):
        load_source_signing_config({})
