"""Tests for telemetry helpers."""

from __future__ import annotations

from idem.telemetry.metrics import children_rss_mb, current_rss_mb, percentile, rss_mb


def test_rss_helpers_return_non_negative_mb():
    assert rss_mb() > 0.0
    assert current_rss_mb() > 0.0
    assert current_rss_mb() <= rss_mb() + 256.0
    assert children_rss_mb() >= 0.0


def test_percentile_handles_empty_and_single_values():
    assert percentile([], 95) == 0.0
    assert percentile([4.2], 50) == 4.2
