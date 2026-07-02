"""Placement: maps a job to a set of devices.

A Placement is a set of devices plus coarse grouping metadata:
- tp_groups: lists of device ids that share a TP group (place on same node)
- pp_groups: ordered stages (lists of device ids)
- ep_groups: lists of device ids that share an EP group (same rack / pod)
- dp_groups: lists of device ids that share a DP group (can span pods)

The placement also stores a human-readable explanation so schedulers can
export "why this job was placed here" for the very-plus feature.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .cluster import Cluster, Device
from .network import LinkTier, NetworkTopology


@dataclass
class PlacementGroup:
    group_type: str                 # "tp" | "pp_stage" | "ep" | "dp"
    group_id: int
    device_ids: List[str]


@dataclass
class Placement:
    job_id: str
    device_ids: List[str]
    groups: List[PlacementGroup] = field(default_factory=list)
    explanation: List[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.device_ids)

    def devices(self, cluster: Cluster) -> List[Device]:
        return [cluster.device(did) for did in self.device_ids]

    def locality_score(self, net: NetworkTopology, cluster: Cluster) -> float:
        """Higher = more traffic stays local. In [0, 1]."""
        devs = self.devices(cluster)
        tiers_seen = []
        for g in self.groups:
            ids = g.device_ids
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = cluster.device(ids[i]), cluster.device(ids[j])
                    tiers_seen.append(net.tier_for(a, b))
        if not tiers_seen:
            return 1.0
        weights = {
            LinkTier.INTRA_NODE: 1.0,
            LinkTier.INTRA_RACK: 0.8,
            LinkTier.INTRA_POD: 0.5,
            LinkTier.INTER_POD: 0.2,
        }
        return sum(weights[t] for t in tiers_seen) / len(tiers_seen)

    def fragmentation_penalty(self, cluster: Cluster) -> float:
        """Penalty for fragmenting free space across many racks.

        Counts how many racks contain >=1 device of this placement
        but not all devices of the job on that rack.
        """
        rack_usage: Dict[Tuple[int, int], int] = {}
        for dev in self.devices(cluster):
            key = (dev.pod_idx, dev.rack_idx)
            rack_usage[key] = rack_usage.get(key, 0) + 1
        # The fewer racks that hold all-to-most devices, the better.
        touched = len(rack_usage)
        # perfect = 1 rack for small jobs, slightly more for big ones
        return max(0.0, touched - 1) / max(self.size, 1)

    def average_tier_distance(self, net: NetworkTopology, cluster: Cluster) -> float:
        """Average tier distance across all intra-group pairs (lower = better)."""
        tier_value = {
            LinkTier.INTRA_NODE: 0, LinkTier.INTRA_RACK: 1,
            LinkTier.INTRA_POD: 2, LinkTier.INTER_POD: 3,
        }
        total, count = 0, 0
        for g in self.groups:
            ids = g.device_ids
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    total += tier_value[net.tier_for(
                        cluster.device(ids[i]), cluster.device(ids[j]))]
                    count += 1
        return total / max(count, 1)


def explain_placement(placement: Placement, net: NetworkTopology,
                      cluster: Cluster) -> str:
    lines = []
    lines.append(f"Job {placement.job_id}: placement of {placement.size} devices")
    if placement.explanation:
        for e in placement.explanation:
            lines.append(f"  - {e}")
    lines.append(f"  Locality score: {placement.locality_score(net, cluster):.3f}")
    lines.append(f"  Avg tier distance: {placement.average_tier_distance(net, cluster):.2f}")
    lines.append(f"  Fragmentation penalty: {placement.fragmentation_penalty(cluster):.3f}")
    for g in placement.groups:
        tiers = []
        for i in range(min(3, len(g.device_ids))):
            for j in range(i + 1, min(3, len(g.device_ids))):
                tiers.append(net.tier_for(
                    cluster.device(g.device_ids[i]),
                    cluster.device(g.device_ids[j])).value)
        lines.append(f"  {g.group_type}[{g.group_id}]: {len(g.device_ids)} devices "
                     f"(sample tiers: {tiers})")
    return "\n".join(lines)
