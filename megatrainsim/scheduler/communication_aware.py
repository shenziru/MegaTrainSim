"""Communication-Aware Scheduler.

Extends topology-aware placement by actually *estimating* the step time
of candidate placements and choosing the one that minimises it.

This lets us answer "if I place this MoE job here, will its All-to-All
overload cross-pod bandwidth?"
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .base import Scheduler, ScheduleDecision
from ..topology.cluster import Cluster, Health
from ..topology.network import NetworkTopology
from ..topology.placement import Placement, PlacementGroup
from ..comm.cost_model import StepBreakdown
from ..workload.job import Job


class CommunicationAwareScheduler(Scheduler):

    def __init__(self, cluster: Cluster, net: NetworkTopology,
                 n_candidates: int = 3, seed: int = 0) -> None:
        super().__init__(cluster, net)
        self.rng = random.Random(seed)
        self.n_candidates = n_candidates

    @property
    def name(self) -> str:
        return "communication_aware"

    def attempt(self, job: Job, now: float,
                running_jobs: Optional[List[Job]] = None) -> ScheduleDecision:
        # Build several candidate placements with different "spreads" and
        # choose the one with lowest estimated step time.
        candidates = self._build_candidates(job)
        if not candidates:
            self.stats["rejected"] += 1
            return ScheduleDecision(
                job_id=job.job_id, admitted=False,
                explanation=[f"No admission: cannot allocate {job.world_size} contiguous devices"],
            )

        best = None
        best_score = -1e9
        best_bd: Optional[StepBreakdown] = None
        for placement in candidates:
            bd = self.cost_model.estimate_step(placement, job)
            # score minimises step_time but also penalises comm_ratio
            score = -bd.step_time - 2.0 * bd.communication_ratio
            if score > best_score:
                best_score = score
                best = placement
                best_bd = bd
            # Early exit: if step_time is already very small, no need to keep looking
            if bd.step_time < job.baseline_step_time_sec * 0.5:
                break

        assert best is not None and best_bd is not None  # for typing
        explanation = [
            "Communication-aware placement (candidates evaluated):\n",
            f"  Estimated step time: {best_bd.step_time:.3f}s",
            f"  Communication ratio: {best_bd.communication_ratio:.2%}",
            f"  Compute: {best_bd.compute_sec:.3f}s, "
            f"AllReduce: {best_bd.allreduce_sec:.3f}s, "
            f"AllToAll: {best_bd.alltoall_sec:.3f}s, "
            f"P2P: {best_bd.p2p_sec:.3f}s",
        ]
        placement = best
        placement.explanation = explanation
        self.cluster.allocate(placement.device_ids, job.job_id)
        job.allocated_devices = placement.device_ids
        self.stats["admitted"] += 1
        return ScheduleDecision(
            job_id=job.job_id, admitted=True, placement=placement,
            score=best_score, explanation=explanation,
        )

    def _build_candidates(self, job: Job,
                          ) -> List[Placement]:
        """Build N candidate placements with different locality preferences."""
        par = job.parallelism
        needed = job.world_size
        candidates: List[Placement] = []

        # Helper: collect free device ids
        free = [d.device_id for d in self.cluster.devices
                if d.is_usable and d.health != Health.DOWN]
        if len(free) < needed:
            return []

        # Candidate 1: tight (prefer nodes)
        candidates.append(self._place_locality(job, prefer="node"))
        # Candidate 2: rack-bound
        candidates.append(self._place_locality(job, prefer="rack"))
        # Candidates 3..N: random
        for _ in range(self.n_candidates - 2):
            self.rng.shuffle(free)
            chosen = free[:needed]
            candidates.append(Placement(
                job_id=job.job_id, device_ids=chosen,
                groups=self._build_groups(chosen, job),
            ))

        # de-duplicate
        seen = set()
        unique: List[Placement] = []
        for c in candidates:
            if c is None:
                continue
            key = tuple(sorted(c.device_ids))
            if key in seen:
                continue
            seen.add(key)
            unique.append(c)
        return unique

    def _place_locality(self, job: Job, prefer: str) -> Placement:
        par = job.parallelism
        needed = job.world_size
        tp = par.tp

        # Sort free devices depending on preference
        def key(did: str):
            d = self.cluster.device(did)
            if prefer == "node":
                return (d.pod_idx, d.rack_idx, d.node_idx, d.local_idx)
            if prefer == "rack":
                return (d.pod_idx, d.rack_idx, d.local_idx)
            if prefer == "pod":
                return (d.pod_idx, d.local_idx)
            return (d.pod_idx, d.rack_idx, d.node_idx, d.local_idx)

        free = [did for did in self.cluster.free_device_ids
                if self.cluster.device(did).health != Health.DOWN]
        free.sort(key=key)
        chosen = free[:needed]
        return Placement(
            job_id=job.job_id, device_ids=chosen,
            groups=self._build_groups(chosen, job),
            explanation=[f"Comm-aware candidate (prefer={prefer})"],
        )

    def _build_groups(self, chosen: List[str], job: Job) -> List[PlacementGroup]:
        par = job.parallelism
        groups: List[PlacementGroup] = []
        tp = par.tp
        for g in range(0, len(chosen), tp):
            groups.append(PlacementGroup(
                group_type="tp", group_id=g // tp,
                device_ids=chosen[g:g + tp],
            ))
        pp = par.pp
        chunk = len(chosen) // max(pp, 1)
        for s in range(pp):
            lo, hi = s * chunk, (s + 1) * chunk if s < pp - 1 else len(chosen)
            groups.append(PlacementGroup(
                group_type="pp_stage", group_id=s, device_ids=chosen[lo:hi],
            ))
        return groups
