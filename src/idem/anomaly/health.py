"""Source health monitor (AN-04 support): heartbeat gaps, clock skew, quality collapse."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class SourceState:
    last_event_time: datetime | None = None
    quality_states: list[str] = field(default_factory=list)
    clock_skew_events: int = 0


class SourceHealthMonitor:
    def __init__(
        self,
        max_clock_skew_s: float = 5.0,
        heartbeat_gap_s: float = 10.0,
        quality_window: int = 10,
    ) -> None:
        self.max_clock_skew_s = max_clock_skew_s
        self.heartbeat_gap_s = heartbeat_gap_s
        self.quality_window = quality_window
        self._states: dict[str, SourceState] = {}

    def record(
        self,
        source_id: str,
        event_time: datetime,
        *,
        received_time: datetime | None = None,
        quality_state: str | None = None,
    ) -> list[str]:
        """Return health issue codes for one event (empty when healthy)."""
        issues: list[str] = []
        state = self._states.setdefault(source_id, SourceState())
        if received_time is not None:
            skew = abs((received_time - event_time).total_seconds())
            if skew > self.max_clock_skew_s:
                issues.append("clock_skew")
                state.clock_skew_events += 1
        if state.last_event_time is not None:
            gap = (event_time - state.last_event_time).total_seconds()
            if gap > self.heartbeat_gap_s:
                issues.append("heartbeat_gap")
        state.last_event_time = event_time
        if quality_state is not None:
            state.quality_states.append(quality_state)
            state.quality_states = state.quality_states[-self.quality_window :]
            if len(state.quality_states) == self.quality_window and all(
                q == "insufficient" for q in state.quality_states
            ):
                issues.append("quality_collapse")
        return issues

    def state(self, source_id: str) -> SourceState:
        return self._states.get(source_id, SourceState())
