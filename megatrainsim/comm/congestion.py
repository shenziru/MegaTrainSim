"""Global congestion tracker.

Aggregates active job traffic on each tier link so the CostModel can
see cluster-wide contention when estimating step times.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from ..topology.network import LinkTier, NetworkTopology


@dataclass
class CongestionSnapshot:
    tier_utilization: Dict[LinkTier, float] = field(default_factory=dict)
    congested_links: List[str] = field(default_factory=list)
    cross_rack_traffic_gb: float = 0.0
    cross_pod_traffic_gb: float = 0.0


class CongestionTracker:
    def __init__(self, net: NetworkTopology) -> None:
        self.net = net
        self._snap = CongestionSnapshot()

    def snapshot(self) -> CongestionSnapshot:
        tier_u = {}
        congested: List[str] = []
        for tier, link in self.net.links.items():
            tier_u[tier] = link.utilization
            if link.is_congested:
                congested.append(tier.value)
        for (pod, rack), link in self.net.rack_links.items():
            if link.is_congested:
                congested.append(f"rack{pod}-{rack}")
        self._snap = CongestionSnapshot(
            tier_utilization=tier_u,
            congested_links=congested,
        )
        return self._snap
