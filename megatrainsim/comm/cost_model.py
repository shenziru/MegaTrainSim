"""Per-step communication cost model.

Computes, for a given job placement, the expected step time and
the breakdown by collective kind. Includes:
  - compute time from flops & peak tflops
  - per-group collective time
  - straggler (slow-rank) amplification
  - congestion feedback
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .collective import CollectiveKind, estimate_collective_time
from ..topology.cluster import Cluster, Device
from ..topology.network import LinkTier, NetworkTopology
from ..topology.placement import Placement
from ..workload.job import Job


@dataclass
class StepBreakdown:
    """Timing breakdown for one training step."""
    compute_sec: float = 0.0
    allreduce_sec: float = 0.0
    allgather_sec: float = 0.0
    reducescatter_sec: float = 0.0
    alltoall_sec: float = 0.0
    p2p_sec: float = 0.0
    straggler_penalty_sec: float = 0.0
    slow_rank_count: int = 0

    @property
    def total_comm_sec(self) -> float:
        return (self.allreduce_sec + self.allgather_sec +
                self.reducescatter_sec + self.alltoall_sec + self.p2p_sec)

    @property
    def step_time(self) -> float:
        return (self.compute_sec + self.total_comm_sec +
                self.straggler_penalty_sec)

    @property
    def communication_ratio(self) -> float:
        t = self.step_time
        if t <= 0:
            return 0.0
        return self.total_comm_sec / t

    def as_dict(self) -> Dict[str, float]:
        return {
            "compute_sec": self.compute_sec,
            "allreduce_sec": self.allreduce_sec,
            "allgather_sec": self.allgather_sec,
            "reducescatter_sec": self.reducescatter_sec,
            "alltoall_sec": self.alltoall_sec,
            "p2p_sec": self.p2p_sec,
            "straggler_penalty_sec": self.straggler_penalty_sec,
            "total_comm_sec": self.total_comm_sec,
            "step_time": self.step_time,
            "communication_ratio": self.communication_ratio,
            "slow_rank_count": self.slow_rank_count,
        }


class CommunicationCostModel:
    """Stateless cost model. Feed it placement + topology, get time."""

    def __init__(self, cluster: Cluster, net: NetworkTopology) -> None:
        self.cluster = cluster
        self.net = net

    def estimate_step(self, placement: Placement, job: Job) -> StepBreakdown:
        bd = StepBreakdown()
        devs = placement.devices(self.cluster)

        # --- Compute time ---
        # slowest device bounds the group
        peak_tflops = min(d.effective_tflops for d in devs) if devs else 1000.0
        flops_per_token = 6.0 * job.total_params
        # estimates tokens per step
        tokens_per_step = self._estimate_tokens_per_step(job)
        compute_sec = flops_per_token * tokens_per_step / (job.world_size * peak_tflops * 1e12)
        bd.compute_sec = max(compute_sec, 0.05)

        # --- Per-group collectives ---
        par = job.parallelism
        comm = job.communication
        skew = comm.expert_load_skew

        # Build lists of devices by group:
        # tp_groups: world_size / tp devices per group
        # ep_groups: world_size / ep devices per group
        # dp_groups: world_size / dp devices per group
        # pp: ordered stages
        groups = self._partition_device_groups(placement, job)

        # TP AllReduce (per each TP group)
        allreduce_dev_groups = groups["tp_groups"]
        for grp in allreduce_dev_groups:
            bytes_per = comm.allreduce_gb * 1e9 / max(len(allreduce_dev_groups), 1)
            bd.allreduce_sec = max(
                bd.allreduce_sec,
                estimate_collective_time(
                    CollectiveKind.ALLREDUCE, grp, bytes_per, self.net,
                ),
            )

        # EP All-to-All
        ep_dev_groups = groups["ep_groups"]
        for grp in ep_dev_groups:
            bytes_per = comm.alltoall_gb * 1e9 / max(len(ep_dev_groups), 1)
            bd.alltoall_sec = max(
                bd.alltoall_sec,
                estimate_collective_time(
                    CollectiveKind.ALLTOALL, grp, bytes_per, self.net,
                    expert_skew=skew,
                ),
            )

        # DP ReduceScatter + AllGather (ZeRO, once per DP group)
        dp_dev_groups = groups["dp_groups"]
        for grp in dp_dev_groups:
            bytes_per = comm.reducescatter_gb * 1e9 / max(len(dp_dev_groups), 1)
            bd.reducescatter_sec = max(
                bd.reducescatter_sec,
                estimate_collective_time(
                    CollectiveKind.REDUCESCATTER, grp, bytes_per, self.net,
                ),
            )
            bd.allgather_sec = max(
                bd.allgather_sec,
                estimate_collective_time(
                    CollectiveKind.ALLGATHER, grp, bytes_per, self.net,
                ),
            )

        # PP P2P between consecutive stages
        pp_stages = groups["pp_stages"]
        for i in range(len(pp_stages) - 1):
            src_devs = pp_stages[i]
            dst_devs = pp_stages[i + 1]
            # Pick "representative" pair with worst BW (first-of-stage to first-of-next)
            # Use full group for bottleneck estimation since PP ranks need not
            # all communicate, only paired stages.
            rep = src_devs + dst_devs[:1]
            bytes_per = comm.p2p_gb * 1e9
            bd.p2p_sec += estimate_collective_time(
                CollectiveKind.P2P, rep, bytes_per, self.net,
            )

        # --- Straggler penalty ---
        # devices on slow/tier-far links become slow ranks
        slow_ranks = [
            d for d in devs
            if d.slowdown_factor > 1.05 or d.health != "healthy"
        ]
        bd.slow_rank_count = len(slow_ranks)
        if slow_ranks:
            # Each slow rank adds a fraction of compute time as straggler penalty
            max_slowdown = max(d.slowdown_factor for d in slow_ranks)
            # straggler amplification: can be 10-30% of step
            bd.straggler_penalty_sec = bd.compute_sec * 0.1 * max_slowdown

        return bd

    def estimate_mfu(self, placement: Placement, job: Job) -> float:
        bd = self.estimate_step(placement, job)
        # MFU ≈ compute_sec / step_time (fraction of peak utilisation)
        if bd.step_time <= 0:
            return 0.0
        return max(0.0, min(1.0, bd.compute_sec / bd.step_time))

    def _partition_device_groups(
        self, placement: Placement, job: Job,
    ) -> Dict[str, List[List[Device]]]:
        par = job.parallelism
        devs = placement.devices(self.cluster)
        n = len(devs)
        # Layout assumption (Megatron-style):
        #   outer: dp; then pp; then ep (if MoE); then tp within a device
        # So device[i]'s indices:
        #   dp_i = i % dp
        #   ep_i = (i // dp) % ep
        #   pp_i = (i // (dp * ep)) % pp
        #   tp_i = (i // (dp * ep * pp)) % tp
        tp, pp, ep, dp = par.tp, par.pp, par.ep, par.dp
        tp_groups: Dict[int, List[Device]] = {}
        ep_groups: Dict[int, List[Device]] = {}
        dp_groups: Dict[int, List[Device]] = {}
        pp_stages: Dict[int, List[Device]] = {}
        for k, dev in enumerate(devs):
            dp_i = k % dp
            ep_i = (k // dp) % max(ep, 1)
            pp_i = (k // (dp * max(ep, 1))) % pp
            tp_i = (k // (dp * max(ep, 1) * pp)) % tp
            tp_groups.setdefault(tp_i, []).append(dev)
            ep_groups.setdefault(ep_i, []).append(dev)
            dp_groups.setdefault(dp_i, []).append(dev)
            pp_stages.setdefault(pp_i, []).append(dev)
        return {
            "tp_groups": list(tp_groups.values()),
            "ep_groups": list(ep_groups.values()),
            "dp_groups": list(dp_groups.values()),
            "pp_stages": [pp_stages[i] for i in sorted(pp_stages.keys())],
        }

    def _estimate_tokens_per_step(self, job: Job) -> float:
        if job.tokens_target > 0:
            # Assume 1M-step training run for rough per-step estimate
            return max(1.0, job.tokens_target / 1e6)
        # Fallback: 8M global tokens / dp
        return 8e6 / max(job.parallelism.dp, 1)
