"""Cluster topology: Pod -> Rack -> Node -> Device.

Represents the physical hierarchy of a large GPU/NPU training cluster.
Each level has bandwidth and latency characteristics that affect
collective communication performance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterator, List, Optional, Tuple
import random


class Health(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"  # slow / ECC errors / thermal throttling
    UNHEALTHY = "unhealthy"  # NIC errors, NVLink errors
    DOWN = "down"            # node crash


class DeviceType(str, Enum):
    GPU = "gpu"
    NPU = "npu"


@dataclass
class Device:
    """A single accelerator (GPU/NPU)."""
    device_id: str
    pod_idx: int
    rack_idx: int
    node_idx: int
    local_idx: int
    device_type: DeviceType = DeviceType.GPU
    memory_gb: int = 192
    peak_tflops: float = 1000.0
    health: Health = Health.HEALTHY
    temperature: float = 70.0
    base_failure_rate: float = 3e-4
    slowdown_factor: float = 1.0  # 1.0 = full speed

    nvlink_bw_gbps: float = 900.0
    nic_bw_gbps: float = 400.0
    nic_count: int = 8

    allocated_to: Optional[str] = None  # job_id
    ecc_errors: int = 0
    nic_retransmits: int = 0

    @property
    def qualified_id(self) -> str:
        return f"pod-{self.pod_idx}/rack-{self.rack_idx}/node-{self.node_idx}/dev-{self.local_idx}"

    @property
    def effective_tflops(self) -> float:
        return self.peak_tflops / max(self.slowdown_factor, 1.0)

    @property
    def is_usable(self) -> bool:
        return self.health not in (Health.DOWN,) and self.allocated_to is None

    def __hash__(self) -> int:
        return hash(self.device_id)


@dataclass
class Node:
    pod_idx: int
    rack_idx: int
    node_idx: int
    devices_per_node: int = 8
    devices: List[Device] = field(default_factory=list)
    health: Health = Health.HEALTHY
    nvswitch_bw: float = 900.0

    def __post_init__(self) -> None:
        if not self.devices:
            self.devices = [
                Device(
                    device_id=f"pod-{self.pod_idx}/rack-{self.rack_idx}/node-{self.node_idx}/dev-{i}",
                    pod_idx=self.pod_idx, rack_idx=self.rack_idx,
                    node_idx=self.node_idx, local_idx=i,
                )
                for i in range(self.devices_per_node)
            ]

    @property
    def device_ids(self) -> List[str]:
        return [d.device_id for d in self.devices]

    @property
    def usable_devices(self) -> List[Device]:
        return [d for d in self.devices if d.is_usable]

    @property
    def allocated_devices(self) -> List[Device]:
        return [d for d in self.devices if d.allocated_to is not None]


@dataclass
class Rack:
    pod_idx: int
    rack_idx: int
    nodes_per_rack: int = 12
    nodes: List[Node] = field(default_factory=list)
    tor_uplink_gbps: float = 3200.0

    def __post_init__(self) -> None:
        if not self.nodes:
            self.nodes = [
                Node(pod_idx=self.pod_idx, rack_idx=self.rack_idx, node_idx=i)
                for i in range(self.nodes_per_rack)
            ]

    @property
    def devices(self) -> Iterator[Device]:
        for n in self.nodes:
            for d in n.devices:
                yield d

    @property
    def usable_device_count(self) -> int:
        return sum(1 for d in self.devices if d.is_usable)


@dataclass
class Pod:
    pod_idx: int
    racks_per_pod: int
    nodes_per_rack: int = 12
    devices_per_node: int = 8
    racks: List[Rack] = field(default_factory=list)
    pod_fabric_bw_gbps: float = 6400.0

    def __post_init__(self) -> None:
        if not self.racks:
            self.racks = [
                Rack(pod_idx=self.pod_idx, rack_idx=i,
                     nodes_per_rack=self.nodes_per_rack)
                for i in range(self.racks_per_pod)
            ]

    @property
    def devices(self) -> Iterator[Device]:
        for r in self.racks:
            for d in r.devices:
                yield d


@dataclass
class ClusterConfig:
    pods: int = 10
    racks_per_pod: int = 50
    nodes_per_rack: int = 12
    devices_per_node: int = 8
    spare_nodes_per_pod: int = 2
    failure_rate: float = 3e-4
    seed: int = 42

    @property
    def total_devices(self) -> int:
        return (self.pods * self.racks_per_pod * self.nodes_per_rack +
                self.pods * self.spare_nodes_per_pod) * self.devices_per_node


class Cluster:
    """Top-level cluster abstraction.

    Owns all pods, racks, nodes, devices. Offers O(1) lookups by id
    and helpers for topology-aware scheduling.
    """

    def __init__(self, config: ClusterConfig) -> None:
        self.config = config
        self.pods: List[Pod] = []
        self._device_index: Dict[str, Device] = {}
        self._node_index: Dict[str, Node] = {}
        # Free-device bucket index: rebuild on allocation/release for O(1) free queries
        self._free_devices: List[str] = []
        self._free_set: set = set()
        self._build()

    def _build(self) -> None:
        rng = random.Random(self.config.seed)
        for p in range(self.config.pods):
            pod = Pod(
                pod_idx=p, racks_per_pod=self.config.racks_per_pod,
                nodes_per_rack=self.config.nodes_per_rack,
                devices_per_node=self.config.devices_per_node,
            )
            spare_start = self.config.racks_per_pod * self.config.nodes_per_rack
            for s in range(self.config.spare_nodes_per_pod):
                node = Node(
                    pod_idx=p, rack_idx=spare_start + s,
                    node_idx=0,
                    devices_per_node=self.config.devices_per_node,
                )
                if (not pod.racks
                        or len(pod.racks[-1].nodes) >= self.config.nodes_per_rack):
                    pod.racks.append(Rack(pod_idx=p, rack_idx=len(pod.racks),
                                          nodes_per_rack=self.config.nodes_per_rack))
                pod.racks[-1].nodes.append(node)
            self.pods.append(pod)

        for dev in self.devices:
            self._device_index[dev.device_id] = dev
        for node in self.nodes:
            self._node_index[self._node_key(node.pod_idx, node.rack_idx,
                                            node.node_idx)] = node

        n_total = len(list(self.devices))
        n_degraded = max(1, int(n_total * 0.001))
        n_down = max(1, int(n_total * 0.0003))
        all_devs = list(self.devices)
        rng.shuffle(all_devs)
        for d in all_devs[:n_degraded]:
            d.health = Health.DEGRADED
            d.slowdown_factor = rng.uniform(1.1, 1.4)
        for d in all_devs[n_degraded:n_degraded + n_down]:
            d.health = Health.DOWN

        # Build free-device index (exclude DOWN devices)
        self._rebuild_free_index()

    def _rebuild_free_index(self) -> None:
        self._free_devices = [d.device_id for d in self.devices if d.is_usable]
        self._free_set = set(self._free_devices)

    @staticmethod
    def _node_key(pod: int, rack: int, node: int) -> str:
        return f"pod-{pod}/rack-{rack}/node-{node}"

    def device(self, device_id: str) -> Device:
        return self._device_index[device_id]

    def node(self, pod: int, rack: int, node_idx: int) -> Node:
        return self._node_index[self._node_key(pod, rack, node_idx)]

    @property
    def devices(self) -> Iterator[Device]:
        for pod in self.pods:
            for dev in pod.devices:
                yield dev

    @property
    def nodes(self) -> Iterator[Node]:
        for pod in self.pods:
            for rack in pod.racks:
                for node in rack.nodes:
                    yield node

    @property
    def racks(self) -> Iterator[Rack]:
        for pod in self.pods:
            for rack in pod.racks:
                yield rack

    @property
    def total_devices(self) -> int:
        return sum(1 for _ in self.devices)

    @property
    def usable_devices(self) -> int:
        return len(self._free_set)

    @property
    def free_device_ids(self) -> List[str]:
        return list(self._free_devices)

    def allocate(self, device_ids: List[str], job_id: str) -> None:
        for did in device_ids:
            d = self._device_index[did]
            if d.allocated_to is not None:
                raise ValueError(f"Device {did} already allocated to {d.allocated_to}")
            d.allocated_to = job_id
            if did in self._free_set:
                self._free_set.remove(did)
        # Rebuild free list — O(n) but amortized over admission batching.
        self._free_devices = [did for did in self._free_devices
                              if self._device_index[did].allocated_to is None]

    def release(self, device_ids: List[str]) -> None:
        re_added: List[str] = []
        for did in device_ids:
            d = self._device_index[did]
            if d.allocated_to is None:
                continue
            d.allocated_to = None
            if d.health != Health.DOWN:
                self._free_set.add(did)
                re_added.append(did)
        if re_added:
            self._free_devices.extend(re_added)

    def summary(self) -> Dict[str, int]:
        states = {h: 0 for h in Health}
        for d in self.devices:
            states[d.health] += 1
        allocated = sum(1 for d in self.devices if d.allocated_to is not None)
        return {
            "total": self.total_devices,
            "allocated": allocated,
            "free": self.total_devices - allocated,
            **{f"health_{k.value}": v for k, v in states.items()},
        }
