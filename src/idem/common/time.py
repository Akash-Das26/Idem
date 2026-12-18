"""Time helpers. All timestamps are UTC and timezone-aware."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta


def utcnow() -> datetime:
    return datetime.now(tz=UTC)


def parse_rfc3339(value: str) -> datetime:
    """Parse an RFC 3339 timestamp; require an explicit timezone offset."""
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware (RFC 3339 offset required)")
    return dt.astimezone(UTC)


def iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def effective_time(capture_time: datetime, clock_offset_s: float = 0.0) -> datetime:
    """Effective time = source timestamp + source_clock_offset_s (D-07)."""
    if capture_time.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return capture_time.astimezone(UTC) + timedelta(seconds=float(clock_offset_s))
