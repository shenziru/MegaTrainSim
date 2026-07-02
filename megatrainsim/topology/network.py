"""Network topology: link-level bandwidth/latency, path finding, congestion.

Maps every pair of devices to an abstracted network path with a tier
(intra-node / intra-rack / intra-pod / inter-pod) and estimated bandwidth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, Iterator, List, Tuple
import math

from .cluster import Cluster, Device


class LinkTier(str, Enum):
    INTRA_NODE = "intra_node"   # NVLink / NVSwitch
    INTRA_RACK = "intra_rack"   # ToR NIC
    INTRA_POD = "intra_pod"     # Pod fabric
    INTER_POD = "inter_pod"     # Cluster spine


TIER_BW_GBPS: Dict[LinkTier, float] = {
    LinkTier.INTRA_NODE: 900.0,
    LinkTier.INTRA_RACK: 400.0,
    LinkTier.INTRA_POD: 200.0,
    LinkTier.INTER_POD: 100.0,
}

TIER_BASE_LATENCY_US: Dict[LinkTier, float] = {
    LinkTier.INTRA_NODE: 1.0,
    LinkTier.INTRA_RACK: 5.0,
    LinkTier.INTRA_POD: 20.0,
    LinkTier.INTER_POD: 50.0,
}

TIER_HOP_PENALTY_US = 2.0  # per switch hop beyond base


@dataclass
class Link:
    """A logical network link on a tier.

    Links carry usage counters so the simulator can model congestion:
    effective_bandwidth = tier_bandwidth / (1 + load / capacity)^2
    """
    tier: LinkTier
    capacity_gbps: float
    # current traffic in GB/s summed across active jobs
    load_gbps: float = 0.0
    endpoints: FrozenSet[str] = frozenset()

    @property
    def utilization(self) -> float:
        if self.capacity_gbps <= 0:
            return 1.0
        return min(self.load_gbps / self.capacity_gbps, 1.0)

    @property
    def congestion_factor(self) -> float:
        """Multiplicative slowdown from congestion."""
        u = self.utilization
        return 1.0 + 3.0 * (u ** 2)  # gentle until ~70%, sharp after

    @property
    def effective_bandwidth_gbps(self) -> float:
        return self.capacity_gbps / self.congestion_factor

    @property
    def is_congested(self) -> bool:
        return self.utilization > 0.7


@dataclass
class NetworkTopology:
    """Maintains link state keyed by tier.

    For simplicity we aggregate the full cluster fabric into one link per
    tier. This is a common approximation used in academic cluster
    simulators where the exact switch graph is unnecessary. For higher
    fidelity the Link objects could be scoped per-rack / per-pod.
    """

    cluster: Cluster
    links: Dict[LinkTier, Link] = field(default_factory=dict)
    # per-rack ToR load (rack-scoped links)
    rack_links: Dict[Tuple[int, int], Link] = field(default_factory=dict)
    # per-pod fabric load (pod-scoped links)
    pod_links: Dict[int, Link] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for tier, bw in TIER_BW_GBPS.items():
            self.links[tier] = Link(tier=tier, capacity_gbps=bw)
        for rack in self.cluster.racks:
            self.rack_links[(rack.pod_idx, rack.rack_idx)] = Link(
                tier=LinkTier.INTRA_RACK,
                capacity_gbps=rack.tor_uplink_gbps,
            )
        for pod in self.cluster.pods:
            self.pod_links[pod.pod_idx] = Link(
                tier=LinkTier.INTRA_POD,
                capacity_gbps=pod.pod_fabric_bw_gbps,
            )

    @staticmethod
    def tier_for(a: Device, b: Device) -> LinkTier:
        if a.pod_idx == b.pod_idx and a.rack_idx == b.rack_idx and a.node_idx == b.node_idx:
            return LinkTier.INTRA_NODE
        if a.pod_idx == b.pod_idx and a.rack_idx == b.rack_idx:
            return LinkTier.INTRA_RACK
        if a.pod_idx == b.pod_idx:
            return LinkTier.INTRA_POD
        return LinkTier.INTER_POD

    def effective_bandwidth(self, a: Device, b: Device) -> float:
        tier = self.tier_for(a, b)
        base_bw = self.links[tier].effective_bandwidth_gbps
        # Apply end-device NIC bandwidth cap
        return min(base_bw, min(a.nic_bw_gbps, b.nic_bw_gbps))

    def base_latency_us(self, a: Device, b: Device) -> float:
        tier = self.tier_for(a, b)
        return TIER_BASE_LATENCY_US[tier]

    def distance_hops(self, a: Device, b: Device) -> int:
        """Approximate switch hop count between two devices."""
        tier = self.tier_for(a, b)
        if tier == LinkTier.INTRA_NODE:
            return 0
        if tier == LinkTier.INTRA_RACK:
            return 1
        if tier == LinkTier.INTRA_POD:
            return 3  # ToR -> leaf -> spine within pod
        return 5      # ToR -> leaf -> spine -> super-spine -> remote pod

    def record_traffic(self, a: Device, b: Device, bytes_gb: float) -> None:
        """Add load to the relevant tier link for congestion tracking."""
        tier = self.tier_for(a, b)
        self.links[tier].load_gbps += bytes_gb
        if tier in (LinkTier.INTRA_RACK, LinkTier.INTRA_POD, LinkTier.INTER_POD):
            key = (a.pod_idx, a.rack_idx)
            self.rack_links[key].load_gbps += bytes_gb
        if tier in (LinkTier.INTRA_POD, LinkTier.INTER_POD):
            self.pod_links[a.pod_idx].load_gbps += bytes_gb

    def reset_traffic(self) -> None:
        for link in self.links.values():
            link.load_gbps = 0.0
        for link in self.rack_links.values():
            link.load_gbps = 0.0
        for link in self.pod_links.values():
            link.load_gbps = 0.0

    def congested_links(self, threshold: float = 0.7) -> Iterator[Link]:
        for link in self.links.values():
            if link.utilization > threshold:
                yield link
        for link in self.rack_links.values():
            if link.utilization > threshold:
                yield link

    def tier_stats(self) -> Dict[str, Dict[str, float]]:
        return {
            tier.value: {
                "utilization": link.utilization,
                "effective_bw_gbps": link.effective_bandwidth_gbps,
            }
            for tier, link in self.links.items()
        }
