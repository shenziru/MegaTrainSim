"""Collective communication cost estimation.

Implements approximations for:
  - AllReduce / AllGather / ReduceScatter (ring algorithm)
  - All-to-All (MoE token dispatch, hotspot-aware)
  - Pipeline P2P

Reference model (simplified from NCCL/SCCL analyses):
  - AllReduce: alpha_lat * hops + 2*(n-1)/n * bytes / bw
  - AllGather / ReduceScatter: alpha_lat * hops + (n-1)/n * bytes / bw
  - All-to-All w/ skew: alpha_lat * (n-1)/max(n/4,1) + bytes * skew / bw
  - P2P: alpha_lat + bytes / bw

Bottleneck per group is computed in O(group) by scanning topologically
extreme members (node, rack, pod) rather than all-pairs.
"""

from __future__ import annotations

from enum import Enum
from typing import List

from ..topology.cluster import Device
from ..topology.network import LinkTier, NetworkTopology


class CollectiveKind(str, Enum):
    ALLREDUCE = "allreduce"
    ALLGATHER = "allgather"
    REDUCESCATTER = "reducescatter"
    ALLTOALL = "alltoall"
    P2P = "p2p"


# (tier, base_latency_us, estimated_switch_hops)
_TIER_PROPS = {
    LinkTier.INTRA_NODE: (1.0, 0),
    LinkTier.INTRA_RACK: (5.0, 1),
    LinkTier.INTRA_POD: (20.0, 3),
    LinkTier.INTER_POD: (50.0, 5),
}


def _group_bottleneck(devices: List[Device], net: NetworkTopology,
                      ) -> tuple[float, float]:
    """Return (bottleneck_bw_gbps, bottleneck_latency_us, estimated_hops)
    for the group in O(group) by tracking the most extreme members.

    The bottleneck is determined by the lowest effective bandwidth along
    any edge; we approximate it by grouping devices by their (pod, rack,
    node) and tracking extremes.
    """
    if len(devices) < 2:
        return (float("inf"), 0.0, 0)

    # Find extremes: track min/max pod, rack, node
    pods: set[int] = set()
    racks: set[tuple[int, int]] = set()
    nodes: set[tuple[int, int, int]] = set()
    for d in devices:
        pods.add(d.pod_idx)
        racks.add((d.pod_idx, d.rack_idx))
        nodes.add((d.pod_idx, d.rack_idx, d.node_idx))

    if len(pods) > 1:
        tier = LinkTier.INTER_POD
    elif len(racks) > 1:
        tier = LinkTier.INTRA_POD
    elif len(nodes) > 1:
        tier = LinkTier.INTRA_RACK
    else:
        tier = LinkTier.INTRA_NODE

    base_lat, hops = _TIER_PROPS[tier]

    # Bottleneck bandwidth is the worst of representative "boundary" picks
    # (leftmost/rightmost member of any dimension).
    bw = float("inf")
    # Take first + last device + one random pair as representatives.
    reps = [devices[0], devices[-1]]
    if len(devices) > 2:
        reps.append(devices[len(devices) // 2])
    for i in range(len(reps)):
        for j in range(i + 1, len(reps)):
            bw = min(bw, net.effective_bandwidth(reps[i], reps[j]))
    # Per-device NIC BW cap applies
    for d in reps:
        bw = min(bw, d.nic_bw_gbps)
    return bw, base_lat, hops


def estimate_collective_time(
    kind: CollectiveKind,
    devices: List[Device],
    bytes_total: float,
    net: NetworkTopology,
    expert_skew: float = 1.0,
) -> float:
    """Estimate collective runtime in seconds. bytes_total in bytes."""
    n = len(devices)
    if n < 2 or bytes_total <= 0:
        return 0.0

    bw_gbps, base_lat_us, hops = _group_bottleneck(devices, net)
    switch_us = max(0, hops - 1) * 0.5
    alpha_s = (base_lat_us + switch_us) * 1e-6

    bytes_gb = bytes_total / 1e9

    if kind == CollectiveKind.ALLREDUCE:
        factor = 2.0 * (n - 1) / n
        return alpha_s * hops + factor * bytes_gb / bw_gbps

    if kind in (CollectiveKind.ALLGATHER, CollectiveKind.REDUCESCATTER):
        factor = (n - 1) / n
        return alpha_s * hops + factor * bytes_gb / bw_gbps

    if kind == CollectiveKind.ALLTOALL:
        return (alpha_s * (n - 1) / max(n / 4, 1)
                + bytes_gb * expert_skew / bw_gbps)

    if kind == CollectiveKind.P2P:
        return alpha_s + bytes_gb / bw_gbps

    return alpha_s + bytes_gb / bw_gbps
