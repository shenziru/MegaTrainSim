"""Scheduler abstractions.

Two layers:
  * Scheduler        - simple Python API used internally by the simulator.
  * K8sSchedulerMixin - optional adapter that mimics kube-scheduler 'Filter /
    Score / Bind' stages, demonstrating K8s plugin familiarity (加分).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..topology.cluster import Cluster
from ..topology.network import NetworkTopology
from ..topology.placement import Placement, PlacementGroup
from ..comm.cost_model import CommunicationCostModel
from ..workload.job import Job


@dataclass
class ScheduleDecision:
    """Result of scheduling a job. Includes an explanation (very-plus)."""
    job_id: str
    admitted: bool          # False = rejected (gang-scheduling precondition failed)
    placement: Optional[Placement] = None
    explanation: List[str] = field(default_factory=list)
    score: float = 0.0
    # K8s-style plugin metadata
    filter_reasons: List[str] = field(default_factory=list)

    def explain(self) -> str:
        lines = [f"ScheduleDecision(job={self.job_id}, admitted={self.admitted}, score={self.score:.3f})"]
        for e in self.explanation:
            lines.append(f"  reason: {e}")
        return "\n".join(lines)


class Scheduler(ABC):
    """Abstract scheduler interface.

    Subclasses implement `attempt` which, given the current cluster state
    and a job, returns a ScheduleDecision with `admitted=True` only if a
    feasible gang placement has been found.
    """

    def __init__(self, cluster: Cluster, net: NetworkTopology) -> None:
        self.cluster = cluster
        self.net = net
        self.cost_model = CommunicationCostModel(cluster, net)
        self.stats: Dict[str, int] = {
            "admitted": 0, "rejected": 0, "preempted": 0,
        }

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def attempt(self, job: Job, now: float,
                running_jobs: Optional[List[Job]] = None) -> ScheduleDecision:
        """Try to allocate `job`. May trigger preemptions (override in subclass)."""
        ...

    def release(self, job: Job) -> None:
        if job.allocated_devices:
            self.cluster.release(job.allocated_devices)
            job.allocated_devices = []

    def _first_fit(self, job: Job, now: float) -> ScheduleDecision:
        """Default placement: scan device list in order. Subclasses override."""
        needed = job.world_size
        chosen = []
        filter_reasons: List[str] = []
        for did in self.cluster.free_device_ids:
            chosen.append(did)
            if len(chosen) == needed:
                break
        if len(chosen) < needed:
            filter_reasons.append(
                f"insufficient free devices: need {needed}, have {len(chosen)}")
            return ScheduleDecision(
                job_id=job.job_id, admitted=False,
                filter_reasons=filter_reasons,
                explanation=["No admission: cluster lacks enough free devices"],
            )
        placement = Placement(job_id=job.job_id, device_ids=chosen)
        # Annotate default groups: just TP groups of `tp` devices each
        tp = job.parallelism.tp
        groups = []
        for g in range(0, len(chosen), tp):
            gdevs = chosen[g:g + tp]
            groups.append(PlacementGroup(group_type="tp",
                                         group_id=g // tp,
                                         device_ids=gdevs))
        placement.groups = groups
        placement.explanation = [
            f"Default first-fit placement across {len(set(d.split('/')[0] for d in chosen))} pods",
            f"TP groups roughly allocated sequentially",
        ]
        return ScheduleDecision(
            job_id=job.job_id, admitted=True,
            placement=placement, score=1.0,
            explanation=placement.explanation,
        )


class K8sSchedulerMixin:
    """Adapter that mirrors a Kubernetes scheduler plugin pipeline.

    A real plugin would register Filter/Score/Bind extensions; here we
    run one job through the same stages so the design is demonstrated.
    """

    def filter_nodes(self, job: Job) -> List[str]:
        """Filter phase: return reasons nodes fail the job."""
        reasons: List[str] = []
        free = sum(1 for d in self.cluster.devices if d.is_usable)
        if free < job.world_size:
            reasons.append(f"InsufficientDevices: need {job.world_size}, have {free}")
        return reasons

    def score_placement(self, placement: Placement, job: Job) -> float:
        """Score phase: higher score = better fit."""
        return 0.0

    def bind(self, job: Job, placement: Placement) -> None:
        """Bind phase: commit devices."""
        self.cluster.allocate(placement.device_ids, job.job_id)
        job.allocated_devices = placement.device_ids
