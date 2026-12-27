"""Tests for real-time pacing of recorded adapters."""

from __future__ import annotations

import pytest

from idem.ingestion.file_adapter import RealtimePacedAdapter
from idem.ingestion.synthetic import SyntheticAdapter


def test_paced_adapter_sleeps_to_match_frame_rate() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def clock() -> float:
        return now[0]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    adapter = SyntheticAdapter(source_id="rec-01", n_frames=4, fps=4.0)
    paced = RealtimePacedAdapter(adapter, fps=2.0, clock=clock, sleep=sleep)
    frames = list(paced.frames())
    assert len(frames) == 4
    assert [round(value, 6) for value in sleeps] == [0.5, 0.5, 0.5]
    assert paced.late_frames == 0
    assert paced.health().frames_emitted == 4
    assert paced.source_id == "rec-01"


def test_paced_adapter_counts_late_frames_without_sleeping() -> None:
    sleeps: list[float] = []
    times = iter([0.0, 10.0, 20.0, 30.0])
    adapter = SyntheticAdapter(source_id="rec-02", n_frames=3, fps=4.0)
    paced = RealtimePacedAdapter(
        adapter, fps=1.0, clock=lambda: next(times), sleep=lambda seconds: sleeps.append(seconds)
    )
    frames = list(paced.frames())
    assert len(frames) == 3
    assert sleeps == []
    assert paced.late_frames == 2


@pytest.mark.parametrize("fps", [0.0, -1.0, float("nan"), float("inf")])
def test_paced_adapter_rejects_invalid_fps(fps: float) -> None:
    adapter = SyntheticAdapter(n_frames=1)
    with pytest.raises(ValueError):
        RealtimePacedAdapter(adapter, fps=fps)
