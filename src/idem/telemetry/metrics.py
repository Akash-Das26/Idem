"""Telemetry: per-stage timers, percentiles, RSS and throughput helpers."""

from __future__ import annotations

import resource
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class StageTimer:
    samples_ms: dict[str, list[float]] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.samples_ms.setdefault(name, []).append(elapsed_ms)

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for name, samples in self.samples_ms.items():
            out[name] = {
                "count": float(len(samples)),
                "p50_ms": percentile(samples, 50),
                "p95_ms": percentile(samples, 95),
                "p99_ms": percentile(samples, 99),
                "mean_ms": sum(samples) / len(samples) if samples else 0.0,
            }
        return out


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    frac = rank - lower
    return ordered[lower] * (1 - frac) + ordered[upper] * frac


def rss_mb() -> float:
    """Resident set size in MB (max RSS on Linux; ru_maxrss is KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
