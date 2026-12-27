"""Telemetry: per-stage timers, percentiles, RSS and throughput helpers."""

from __future__ import annotations

import os
import sys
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
    """Peak resident set size in MB.

    POSIX: ru_maxrss (KiB). Windows: PeakWorkingSetSize from psapi.
    """
    if sys.platform == "win32":
        return _windows_rss_mb(peak=True)
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def current_rss_mb() -> float:
    """Current resident set size in MB (WorkingSetSize on Windows, VmRSS on Linux)."""
    if sys.platform == "win32":
        return _windows_rss_mb(peak=False)
    try:
        pages = int(open("/proc/self/statm", encoding="utf-8").read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return rss_mb()


def children_rss_mb() -> float:
    """Peak RSS of waited-for child processes in MB (0.0 where unavailable)."""
    if sys.platform == "win32":
        return 0.0
    import resource

    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0


def _windows_rss_mb(*, peak: bool) -> float:
    import ctypes
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
    # WinDLL exists only on Windows, so look it up without importing a stub-incompatible name.
    win_dll = vars(ctypes).get("WinDLL")
    if win_dll is None:
        return 0.0
    kernel32 = win_dll("kernel32", use_last_error=True)
    psapi = win_dll("psapi", use_last_error=True)
    handle = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle), ctypes.byref(counters), counters.cb)
    if not ok:
        return 0.0
    value = counters.PeakWorkingSetSize if peak else counters.WorkingSetSize
    return float(value) / (1024.0 * 1024.0)
