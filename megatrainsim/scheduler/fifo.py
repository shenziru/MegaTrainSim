"""FIFO Gang Scheduler.

Jobs are processed in arrival order. Once a job is at the head of the
queue, we attempt a first-fit placement; if it fails we wait.
"""

from __future__ import annotations

from typing import List, Optional

from .base import Scheduler, ScheduleDecision
from ..topology.placement import Placement, PlacementGroup
from ..workload.job import Job


class FIFOScheduler(Scheduler):

    @property
    def name(self) -> str:
        return "fifo"

    def attempt(self, job: Job, now: float,
                running_jobs: Optional[List[Job]] = None) -> ScheduleDecision:
        decision = self._first_fit(job, now)
        if decision.admitted and decision.placement:
            self.cluster.allocate(decision.placement.device_ids, job.job_id)
            job.allocated_devices = decision.placement.device_ids
            self.stats["admitted"] += 1
        else:
            self.stats["rejected"] += 1
        return decision
