"""Explicit error types for Idem."""

from __future__ import annotations


class IdemError(Exception):
    """Base class for all Idem errors."""


class ConfigError(IdemError):
    """Raised at config load time for a missing or invalid policy configuration.

    reason is one of "config_missing" or "config_invalid" (D-11). A config error
    is never a per-person outcome.
    """

    def __init__(self, message: str, reason: str = "config_invalid", field: str | None = None):
        super().__init__(message)
        self.reason = reason
        self.field = field


class ModelMissingError(IdemError):
    """Raised when a required model file is not present or fails its checksum."""


class FrameDecodeError(IdemError):
    """Raised when a frame source cannot be decoded; adapters may skip and count it."""
