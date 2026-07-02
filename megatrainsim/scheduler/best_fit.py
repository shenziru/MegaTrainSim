"""Best-Fit Scheduler.

When admission is required, choose the set of devices that minimises
fragmentation — i.e. packs jobs into the fewest racks/pods. If multiple
places have the same fragmentation, prefer the least-utilised pod.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from .base import Scheduler, ScheduleDecision
from ..topology.cluster import Cluster
from ..topology.placement import Placement, PlacementGroup
from ..topology.network import NetworkTopology
from ..workload.job import Job


class BestFitScheduler(Scheduler):

    def __init__(self, cluster: Cluster, net: NetworkTopology) -> None:
        super().__init__(cluster, net)

    @property
    def name(self) -> str:
        return "best_fit"

    def attempt(self, job: Job, now: float,
                running_jobs: Optional[List[Job]] = None) -> ScheduleDecision:
        needed = job.world_size

        # Group free devices by (pod, rack) then sort racks by free count desc.
        rack_free: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        for did in self.cluster.free_device_ids:
            d = self.cluster.device(did)
            rack_free[(d.pod_idx, d.rack_idx)].append(did)
        # Sort racks by free count descending (best-fit = fewest free after)
        racks_sorted = sorted(rack_free.items(), key=lambda kv: -len(kv[1]))

        remaining = needed
        chosen: List[str] = []
        for (pod, rack), devs in racks_sorted:
            take = devs[:remaining]
            chosen.extend(take)
            remaining -= len(take)
            if remaining == 0:
                break

        if remaining > 0:
            self.stats["rejected"] += 1
            return ScheduleDecision(
                job_id=job.job_id, admitted=False,
                explanation=[f"No admission: need {needed}, only {len(chosen)} free"],
                filter_reasons=[f"InsufficientDevices"],
            )

        placement = Placement(
            job_id=job.job_id, device_ids=chosen,
            groups=self._build_groups(chosen, job),
            explanation=[
                f"Best-fit: packs {len(chosen)} devices into {len(set(d.split('/')[1] for d in chosen))} racks",
            ],
        )
        self.cluster.allocate(chosen, job.job_id)
        job.allocated_devices = chosen
        self.stats["admitted"] += 1
        return ScheduleDecision(
            job_id=job.job_id, admitted=True, placement=placement, score=1.0,
            explanation=placement.explanation,
        )

    def _build_groups(self, chosen: List[str], job: Job) -> List[PlacementGroup]:
        tp = job.parallelism.tp
        groups = []
        for g in range(0, len(chosen), tp):
            groups.append(PlacementGroup(
                group_type="tp", group_id=g // tp,
                device_ids=chosen[g:g + tp],
            ))
        return groups
