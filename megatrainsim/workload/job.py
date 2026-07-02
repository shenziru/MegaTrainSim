"""Job definitions: the unit of scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import yaml


class JobType(str, Enum):
    DENSE_LLAMA = "dense_llm_pretrain"
    MOE_LLM = "moe_llm_pretrain"
    LONG_CONTEXT = "long_context_training"
    INFERENCE = "inference_serving"
    TRACE_REPLAY = "trace_replay"


class JobPhase(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FAILED = "failed"
    COMPLETED = "completed"


@dataclass
class ParallelConfig:
    tp: int = 1   # tensor parallel size
    pp: int = 1   # pipeline parallel size
    ep: int = 1   # expert parallel size
    dp: int = 1   # data parallel size
    # sequence parallel size (inside TP group)
    sp: int = 1
    # zero stage
    zero_stage: int = 1

    @property
    def world_size(self) -> int:
        return self.tp * self.pp * self.ep * self.dp


@dataclass
class CommunicationProfile:
    """Bytes shipped per training step by collective type."""
    allreduce_gb: float = 0.0        # dense DP all-reduce
    reducescatter_gb: float = 0.0    # ZeRO optimizer step
    allgather_gb: float = 0.0        # ZeRO param gather
    alltoall_gb: float = 0.0         # MoE token dispatch
    p2p_gb: float = 0.0              # PP send/recv
    # expert load skew: 1.0 = uniform
    expert_load_skew: float = 1.0

    @property
    def total_comm_gb(self) -> float:
        return (self.allreduce_gb + self.reducescatter_gb +
                self.allgather_gb + self.alltoall_gb + self.p2p_gb)


@dataclass
class Job:
    """A training or inference job.

    A Job evolves through the lifecycle:
      submitted -> queued -> (running | preempted)* -> completed | failed

    """
    job_id: str
    name: str
    job_type: JobType
    parallelism: ParallelConfig
    communication: CommunicationProfile

    # Model sizing
    total_params: float            # total parameters in the model (e.g. 1.6e12)
    active_params: float = 0       # active params (for MoE)
    tokens_target: float = 0       # total training tokens to process

    # Memory requirements per device (GB)
    memory_per_device_gb: float = 80.0
    # Flops per token (forward + backward ~ 6 * params)
    flops_per_token: float = 0.0
    # Estimated step time on intra-node-only NVLink (slower if placed poorly)
    baseline_step_time_sec: float = 2.0

    # Scheduling metadata
    arrival_time: float = 0.0
    priority: int = 0               # higher = more important
    deadline: Optional[float] = None  # wall-clock SLO for MFU
    target_mfu: float = 0.50
    max_retries: int = 3
    checkpoint_cost_sec: float = 60.0   # wall-clock to persist ckpt

    # Runtime state
    phase: JobPhase = JobPhase.QUEUED
    allocated_devices: List[str] = field(default_factory=list)
    steps_completed: int = 0
    submit_time: float = 0.0
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    preempt_count: int = 0
    fail_count: int = 0
    total_downtime_sec: float = 0.0

    # Output metrics
    step_times: List[float] = field(default_factory=list)
    mfus: List[float] = field(default_factory=list)

    @property
    def world_size(self) -> int:
        return self.parallelism.world_size

    @property
    def jct(self) -> Optional[float]:
        """Job completion time = end - submit."""
        if self.end_time is None or self.start_time is None:
            return None
        return self.end_time - self.submit_time

    @property
    def queue_wait(self) -> Optional[float]:
        if self.start_time is None:
            return None
        return self.start_time - self.submit_time

    @property
    def avg_step_time(self) -> float:
        return sum(self.step_times) / max(len(self.step_times), 1)

    @property
    def avg_mfu(self) -> float:
        return sum(self.mfus) / max(len(self.mfus), 1)

    @property
    def communication_ratio(self) -> float:
        """Fraction of step time spent in communication (derived from model)."""
        if not self.step_times:
            return 0.0
        return self._last_comm_ratio

    @property
    def _last_comm_ratio(self) -> float:
        # Heuristic: comm_ratio scales with total_comm_gb / (baseline_step_time * 1e11)
        total_comm = self.communication.total_comm_gb
        # reference heuristic: 1 GB of AllReduce ~ 30ms on intra-pod
        ref_sec = total_comm / 33.0
        return min(0.95, ref_sec / max(self.baseline_step_time_sec, ref_sec + 1e-6))

    @property
    def is_compute_bound(self) -> bool:
        return self.communication_ratio < 0.3

    def admitted_under(self, scheduler: object) -> bool:
        return self.phase == JobPhase.RUNNING

    @property
    def scale(self) -> int:
        return self.world_size

    def to_dict(self) -> Dict:
        return {
            "job_id": self.job_id,
            "name": self.name,
            "type": self.job_type.value,
            "world_size": self.world_size,
            "tp": self.parallelism.tp,
            "pp": self.parallelism.pp,
            "ep": self.parallelism.ep,
            "dp": self.parallelism.dp,
            "total_comm_gb": self.communication.total_comm_gb,
            "priority": self.priority,
            "phase": self.phase.value,
            "submit_time": self.submit_time,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "jct": self.jct,
            "queue_wait": self.queue_wait,
            "avg_step_time": self.avg_step_time,
            "avg_mfu": self.avg_mfu,
            "steps_completed": self.steps_completed,
            "preempt_count": self.preempt_count,
            "fail_count": self.fail_count,
        }

    @classmethod
    def from_yaml(cls, path: str) -> List["Job"]:
        """Parse a YAML workload file into a list of Job objects."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        jobs: List[Job] = []
        for entry in data.get("jobs", []):
            par = ParallelConfig(**entry.get("parallelism", {}))
            comm = CommunicationProfile(**entry.get("communication", {}))
            j = cls(
                job_id=entry["job_id"],
                name=entry["name"],
                job_type=JobType(entry["job_type"]),
                parallelism=par,
                communication=comm,
                total_params=entry.get("total_params", 0),
                active_params=entry.get("active_params", 0),
                tokens_target=entry.get("tokens_target", 0),
                memory_per_device_gb=entry.get("memory_per_device_gb", 80),
                baseline_step_time_sec=entry.get("baseline_step_time_sec", 2.0),
                arrival_time=entry.get("arrival_time", 0.0),
                priority=entry.get("priority", 0),
                deadline=entry.get("deadline"),
                target_mfu=entry.get("target_mfu", 0.5),
                max_retries=entry.get("max_retries", 3),
            )
            jobs.append(j)
        return jobs
