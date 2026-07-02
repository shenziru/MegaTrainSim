"""Checkpoint manager.

Tracks how much wall-clock is wasted on checkpoint save/load and
how many steps a job has to replay on recovery.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

from ..workload.job import Job


@dataclass
class CheckpointStats:
    job_id: str
    save_count: int = 0
    load_count: int = 0
    total_save_sec: float = 0.0
    total_load_sec: float = 0.0
    steps_replayed: int = 0


class CheckpointManager:
    def __init__(self) -> None:
        self.stats: Dict[str, CheckpointStats] = {}

    def save(self, job: Job, now: float) -> float:
        cs = self.stats.setdefault(job.job_id, CheckpointStats(job_id=job.job_id))
        cs.save_count += 1
        cs.total_save_sec += job.checkpoint_cost_sec
        return job.checkpoint_cost_sec

    def load(self, job: Job, last_completed_step: int) -> float:
        cs = self.stats.setdefault(job.job_id, CheckpointStats(job_id=job.job_id))
        cs.load_count += 1
        cs.total_load_sec += job.checkpoint_cost_sec
        return job.checkpoint_cost_sec

    def summary(self) -> Dict[str, CheckpointStats]:
        return self.stats
