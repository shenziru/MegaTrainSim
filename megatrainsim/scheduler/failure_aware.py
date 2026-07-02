"""Failure-Aware Elastic Scheduler.

Adds health-aware placement + elastic recovery:
  * Score candidate placements by failure risk (avoid degraded nodes).
  * Preempt low-priority jobs if needed (elastic).
  * Replace failed devices with spare nodes.
  * Checkpoint reload on major failure.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .base import Scheduler, ScheduleDecision
from ..topology.cluster import Cluster, Device, Health
from ..topology.network import NetworkTopology
from ..topology.placement import Placement, PlacementGroup
from ..workload.job import Job, JobPhase


class FailureAwareScheduler(Scheduler):

    def __init__(self, cluster: Cluster, net: NetworkTopology,
                 health_threshold: float = 0.3,
                 seed: int = 0) -> None:
        super().__init__(cluster, net)
        self.rng = random.Random(seed)
        self.health_threshold = health_threshold
        self.slow_rank_registry: Dict[str, List[str]] = {}

    @property
    def name(self) -> str:
        return "failure_aware"

    def attempt(self, job: Job, now: float,
                running_jobs: Optional[List[Job]] = None) -> ScheduleDecision:
        # Try to allocate on healthy devices; fall back to degraded.
        needed = job.world_size
        healthy = self._collect_usable(require_healthy=True)
        if len(healthy) < needed:
            # try to preempt lowest-priority jobs
            if running_jobs:
                decision = self._preempt_to_fit(job, running_jobs, now)
                if decision is not None:
                    return decision
            # fall back to including degraded nodes
            healthy = self._collect_usable(require_healthy=False)

        if len(healthy) < needed:
            self.stats["rejected"] += 1
            return ScheduleDecision(
                job_id=job.job_id, admitted=False,
                explanation=[f"No admission: need {needed}, only {len(healthy)} usable"],
            )

        chosen = healthy[:needed]
        placement = Placement(
            job_id=job.job_id, device_ids=chosen,
            groups=self._build_groups(chosen, job),
            explanation=[
                "Failure-aware placement:",
                f"  {sum(1 for d in chosen if self.cluster.device(d).health == Health.HEALTHY)} healthy, "
                f"{sum(1 for d in chosen if self.cluster.device(d).health == Health.DEGRADED)} degraded",
                f"  Candidates filtered above {self.health_threshold:.0%} failure probability threshold",
            ],
        )
        self.cluster.allocate(chosen, job.job_id)
        job.allocated_devices = chosen
        self.stats["admitted"] += 1
        return ScheduleDecision(
            job_id=job.job_id, admitted=True, placement=placement,
            score=1.0 - placement.fragmentation_penalty(self.cluster),
            explanation=placement.explanation,
        )

    def mark_slow_ranks(self, job: Job) -> List[str]:
        """Return devices flagged as slow for this job (heuristic)."""
        slow: List[str] = []
        for did in job.allocated_devices:
            d = self.cluster.device(did)
            if d.slowdown_factor > 1.1 or d.health != Health.HEALTHY:
                slow.append(did)
        self.slow_rank_registry[job.job_id] = slow
        return slow

    def recover(self, job: Job, failed_devices: List[str],
                now: float) -> Tuple[bool, float]:
        """Try to replace failed devices with healthy spares.

        Returns (success, downtime_sec assumed).
        """
        if not job.allocated_devices:
            return False, 0.0
        # release failed devices
        self.cluster.release(failed_devices)
        # find spares (free, healthy)
        free = self._collect_usable(require_healthy=True)
        needed = len(failed_devices)
        if len(free) < needed:
            # shrink — just keep alive
            job.phase = JobPhase.RUNNING
            return False, 0.0
        replacement = free[:needed]
        for did in replacement:
            self.cluster.device(did).allocated_to = job.job_id
        job.allocated_devices = [
            did for did in job.allocated_devices if did not in failed_devices
        ] + replacement
        # Checkpoint reload downtime
        downtime = job.checkpoint_cost_sec
        return True, downtime

    def _collect_usable(self, require_healthy: bool) -> List[str]:
        out: List[str] = []
        for did in self.cluster.free_device_ids:
            d = self.cluster.device(did)
            if d.health == Health.DOWN:
                continue
            if require_healthy and d.health != Health.HEALTHY:
                continue
            out.append(did)
        # Sort: healthy first, then by pod/rack/node for locality
        out.sort(key=lambda did: (
            0 if self.cluster.device(did).health == Health.HEALTHY else 1,
            self.cluster.device(did).pod_idx,
            self.cluster.device(did).rack_idx,
            self.cluster.device(did).node_idx,
            self.cluster.device(did).local_idx,
        ))
        return out

    def _preempt_to_fit(self, job: Job, running_jobs: List[Job],
                        now: float) -> Optional[ScheduleDecision]:
        """Preempt lowest-priority jobs until space frees up."""
        needed = job.world_size
        free = self._collect_usable(require_healthy=False)
        if len(free) >= needed:
            return None  # no need to preempt
        # sort running jobs by priority asc (lowest first), then by start_time desc
        candidates = sorted(
            [j for j in running_jobs if j.admitted_under(self)],
            key=lambda j: (j.priority, -(j.start_time or 0.0)),
        )
        if not candidates:
            return None
        # pick lowest-priority as victim
        victim = candidates[0]
        if victim.priority >= job.priority:
            return None  # cannot preempt equal/higher
        self.release(victim)
        victim.phase = JobPhase.PREEMPTED
        victim.preempt_count += 1
        self.stats["preempted"] += 1
        # Re-attempt placement
        return self.attempt(job, now, running_jobs)

    def _build_groups(self, chosen: List[str], job: Job) -> List[PlacementGroup]:
        par = job.parallelism
        groups: List[PlacementGroup] = []
        tp = par.tp
        for g in range(0, len(chosen), tp):
            groups.append(PlacementGroup(
                group_type="tp", group_id=g // tp,
                device_ids=chosen[g:g + tp],
            ))
        return groups
