"""Topology-Aware Scheduler.

Score each candidate placement by locality:

    score = alpha * locality_score
          - beta * fragmentation
          - gamma * congestion_prediction
          - delta * failure_risk

We build the placement greedily group-by-group so TP / EP preferences
are honoured.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .base import Scheduler, ScheduleDecision
from ..topology.cluster import Cluster, Device, Health
from ..topology.network import LinkTier, NetworkTopology
from ..topology.placement import Placement, PlacementGroup
from ..workload.job import Job


@dataclass
class TopologyAwareWeights:
    alpha: float = 1.0    # locality
    beta: float = 0.5     # fragmentation
    gamma: float = 0.3    # congestion
    delta: float = 0.4    # failure risk


class TopologyAwareScheduler(Scheduler):

    def __init__(self, cluster: Cluster, net: NetworkTopology,
                 weights: Optional[TopologyAwareWeights] = None) -> None:
        super().__init__(cluster, net)
        self.weights = weights or TopologyAwareWeights()

    @property
    def name(self) -> str:
        return "topology_aware"

    def attempt(self, job: Job, now: float,
                running_jobs: Optional[List[Job]] = None) -> ScheduleDecision:
        par = job.parallelism
        needed = job.world_size
        if needed <= 0:
            return ScheduleDecision(job_id=job.job_id, admitted=False)

        # Build bucket structures from the cluster's maintained free set.
        free_by_node: Dict[Tuple[int, int, int], List[str]] = defaultdict(list)
        free_by_rack: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        for did in self.cluster.free_device_ids:
            d = self.cluster.device(did)
            free_by_node[(d.pod_idx, d.rack_idx, d.node_idx)].append(did)
            free_by_rack[(d.pod_idx, d.rack_idx)].append(did)

        chosen: List[str] = []
        explanation: List[str] = []

        # Step 1: allocate TP groups on full nodes
        tp = par.tp
        remaining_tp_groups = needed // tp
        for (pod, rack, node), devs in free_by_node.items():
            if remaining_tp_groups == 0:
                break
            while len(devs) >= tp and remaining_tp_groups > 0:
                chosen.extend(devs[:tp])
                devs[:] = devs[tp:]
                remaining_tp_groups -= 1

        # Step 2: fill remainder with any free device in rack order
        chosen_set = set(chosen)
        if remaining_tp_groups > 0 or len(chosen) < needed:
            for (rack_key, devs) in free_by_rack.items():
                while devs and len(chosen) < needed:
                    did = devs.pop(0)
                    if did in chosen_set:
                        continue
                    chosen.append(did)
                    chosen_set.add(did)
                if len(chosen) >= needed:
                    break

        if len(chosen) < needed:
            self.stats["rejected"] += 1
            return ScheduleDecision(
                job_id=job.job_id, admitted=False,
                explanation=[f"No admission: need {needed}, got {len(chosen)}"],
            )

        placement = Placement(
            job_id=job.job_id, device_ids=chosen,
            groups=self._build_groups(chosen, job),
            explanation=[
                "Topology-aware placement:",
                f"  TP groups ({par.tp} per group) placed on same NVSwitch node first",
                f"  Span {len(set(d.split('/')[1] for d in chosen))} racks, "
                f"{len(set(d.split('/')[0] for d in chosen))} pods",
            ],
        )
        score = self._score(placement, job)
        self.cluster.allocate(chosen, job.job_id)
        job.allocated_devices = chosen
        self.stats["admitted"] += 1
        return ScheduleDecision(
            job_id=job.job_id, admitted=True, placement=placement,
            score=score, explanation=placement.explanation,
        )

    def _score(self, placement: Placement, job: Job) -> float:
        w = self.weights
        locality = placement.locality_score(self.net, self.cluster)
        fragmentation = placement.fragmentation_penalty(self.cluster)
        congestion = self._congestion_prediction(placement, job)
        failure_risk = self._failure_risk(placement)
        return (w.alpha * locality - w.beta * fragmentation -
                w.gamma * congestion - w.delta * failure_risk)

    def _congestion_prediction(self, placement: Placement, job: Job) -> float:
        # Sum tier utilization that would be added if we placed the job here
        total_comm = job.communication.total_comm_gb
        return min(1.0, total_comm / 1000.0)

    def _failure_risk(self, placement: Placement) -> float:
        free_health = []
        for did in placement.device_ids:
            d = self.cluster.device(did)
            if d.health == Health.HEALTHY:
                free_health.append(1.0)
            elif d.health == Health.DEGRADED:
                free_health.append(0.5)
            else:
                free_health.append(0.0)
        return 1.0 - (sum(free_health) / max(len(free_health), 1))

    def _build_groups(self, chosen: List[str], job: Job) -> List[PlacementGroup]:
        par = job.parallelism
        groups: List[PlacementGroup] = []
        # TP groups first
        tp = par.tp
        for g in range(0, len(chosen), tp):
            groups.append(PlacementGroup(
                group_type="tp", group_id=g // tp,
                device_ids=chosen[g:g + tp],
            ))
        # PP stages (split groups into chunks of world_size / pp)
        pp = par.pp
        chunk = len(chosen) // max(pp, 1)
        for s in range(pp):
            lo, hi = s * chunk, (s + 1) * chunk if s < pp - 1 else len(chosen)
            groups.append(PlacementGroup(
                group_type="pp_stage", group_id=s,
                device_ids=chosen[lo:hi],
            ))
        return groups
