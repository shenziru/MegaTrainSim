"""Simulation event types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class EventKind(str, Enum):
    ARRIVAL = "arrival"
    STEP_DONE = "step_done"
    CHECKPOINT = "checkpoint"
    FAULT = "fault"
    COMPLETION = "completion"
    PREEMPTION = "preemption"
    RECOVERY = "recovery"


@dataclass
class SimEvent:
    kind: EventKind
    time: float
    job_id: str
    payload: Optional[dict] = None
