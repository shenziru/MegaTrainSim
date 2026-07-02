"""Failure injection module.

Four failure modes from design.md:
  1. GPU throttling (slowdown, recoverable)
  2. NIC errors (treated as transient)
  3. Switch port congestion (bandwidth reduction)
  4. Full node crash (requires replacement + checkpoint reload)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Iterator, List, Optional, Tuple

from ..topology.cluster import Cluster, Device, Health


class FailureKind(str, Enum):
    GPU_THROTTLE = "gpu_throttle"
    NIC_ERROR = "nic_error"
    SWITCH_CONGESTION = "switch_congestion"
    NODE_CRASH = "node_crash"


@dataclass
class FailureEvent:
    kind: FailureKind
    time: float
    target_id: str           # device_id or "pod-X/rack-Y"
    affected_job_ids: List[str]
    recovery_time: float     # when it heals (0 = permanent for this sim)


class FailureInjector:
    """Pre-generates a timeline of failures based on MTTF/MTTR models."""

    def __init__(self, cluster: Cluster, seed: int = 123) -> None:
        self.cluster = cluster
        self.rng = random.Random(seed)
        self.events: List[FailureEvent] = []

    def generate(self, duration_sec: float,
                 event_rate_per_hour: float = 6.0
                 ) -> List[FailureEvent]:
        """Generate failure events at Poisson rate.

        Kinds are mixed by the policy below.
        """
        deg = list(self.cluster.devices)
        non_down = [d for d in deg if d.health != Health.DOWN]
        total_rate = event_rate_per_hour / 3600.0  # per second
        t = float(self.rng.expovariate(total_rate))
        events: List[FailureEvent] = []
        while t < duration_sec:
            # Pick a failure kind
            kind = self.rng.choices(
                [FailureKind.GPU_THROTTLE, FailureKind.NIC_ERROR,
                 FailureKind.SWITCH_CONGESTION, FailureKind.NODE_CRASH],
                [0.5, 0.25, 0.15, 0.10], k=1,
            )[0]
            target = self.rng.choice(non_down)
            if kind == FailureKind.GPU_THROTTLE:
                events.append(FailureEvent(
                    kind=kind, time=t,
                    target_id=target.device_id,
                    affected_job_ids=[],
                    recovery_time=t + self.rng.uniform(300, 1800),
                ))
                target.slowdown_factor = self.rng.uniform(1.3, 2.0)
                target.health = Health.DEGRADED
            elif kind == FailureKind.NIC_ERROR:
                events.append(FailureEvent(
                    kind=kind, time=t,
                    target_id=target.device_id,
                    affected_job_ids=[],
                    recovery_time=t + self.rng.uniform(5, 60),
                ))
                target.health = Health.UNHEALTHY
            elif kind == FailureKind.SWITCH_CONGESTION:
                # Congestion affects a whole rack
                key = (target.pod_idx, target.rack_idx)
                events.append(FailureEvent(
                    kind=kind, time=t,
                    target_id=f"pod-{key[0]}/rack-{key[1]}",
                    affected_job_ids=[],
                    recovery_time=t + self.rng.uniform(60, 600),
                ))
            elif kind == FailureKind.NODE_CRASH:
                # Entire node goes down
                node_key = (target.pod_idx, target.rack_idx, target.node_idx)
                # Find node
                node_devices = [
                    d for d in deg
                    if (d.pod_idx, d.rack_idx, d.node_idx) == node_key
                ]
                affected_jobs = list({d.allocated_to for d in node_devices if d.allocated_to})
                events.append(FailureEvent(
                    kind=kind, time=t,
                    target_id=f"pod-{node_key[0]}/rack-{node_key[1]}/node-{node_key[2]}",
                    affected_job_ids=affected_jobs,
                    recovery_time=t + self.rng.uniform(1800, 7200),
                ))
                for d in node_devices:
                    d.health = Health.DOWN
                    d.allocated_to = None  # devices become "lost" until recovered
            # advance to next event
            t += self.rng.expovariate(total_rate)
        self.events = sorted(events, key=lambda e: e.time)
        return self.events

    def events_at(self, t_lo: float, t_hi: float) -> Iterator[FailureEvent]:
        for ev in self.events:
            if t_lo <= ev.time < t_hi:
                yield ev
