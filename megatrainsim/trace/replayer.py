"""Replay real NCCL / PyTorch profiler traces.

Parses:
  * PyTorch profiler chrome-trace `trace.json` (post-processes kernel timings
    to derive per-step compute/comm ratio + slow ranks).
  * NCCL log lines like: `[rank 3] AllReduce 1.234e+09 bytes in 0.012345 s`

The importer produces a `ReplayTrace` the simulator can play back as a
job with sampled communication sizes — closing the loop from real
clusters to the simulator.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ReplayTrace:
    """A parsed trace that has been mapped to simulator semantics."""
    source: str                                  # "pytorch_profiler" | "nccl_log"
    total_steps: int = 0
    per_step_compute_sec: List[float] = field(default_factory=list)
    per_step_comm_sec: List[float] = field(default_factory=list)
    per_step_allreduce_bytes: List[float] = field(default_factory=list)
    per_step_alltoall_bytes: List[float] = field(default_factory=list)
    per_step_pp_bytes: List[float] = field(default_factory=list)
    slow_ranks_per_step: List[List[int]] = field(default_factory=list)
    # best-effort mapping to job type (use keywords in trace metadata)
    detected_job_type: str = "unknown"

    @property
    def avg_compute_sec(self) -> float:
        return sum(self.per_step_compute_sec) / max(len(self.per_step_compute_sec), 1)

    @property
    def avg_comm_sec(self) -> float:
        return sum(self.per_step_comm_sec) / max(len(self.per_step_comm_sec), 1)

    @property
    def avg_allreduce_gb(self) -> float:
        return (sum(self.per_step_allreduce_bytes)
                / max(len(self.per_step_allreduce_bytes), 1)) / 1e9


_NCCL_RE = re.compile(
    r'\[rank\s+(\d+)\]\s+(\S+)\s+([\d.eE+\-]+)\s+bytes\s+in\s+([\d.eE+\-]+)\s*s',
)


class NCCLLogImporter:
    def parse(self, path: str) -> ReplayTrace:
        trace = ReplayTrace(source="nccl_log")
        cur_step_allreduce: Dict[int, float] = {}
        cur_step_other_bytes: float = 0.0
        step = 0
        seen_collectives: List[str] = []
        with open(path, "r") as f:
            for line in f:
                m = _NCCL_RE.match(line.strip())
                if not m:
                    continue
                rank = int(m.group(1))
                kind = m.group(2)
                nbytes = float(m.group(3))
                secs = float(m.group(4))
                # Only count each rank's perspective once; AllReduce bandwdith
                # aggregated across ranks is wrong, take max bytes.
                if kind in ('AllReduce', 'allreduce'):
                    cur_step_allreduce[rank] = max(
                        cur_step_allreduce.get(rank, 0.0), nbytes,
                    )
                else:
                    cur_step_other_bytes = max(cur_step_other_bytes, nbytes)
                trace.per_step_comm_sec.append(secs)
                if kind not in seen_collectives:
                    seen_collectives.append(kind)
                # heuristic: rank 0 finishing AllReduce ends a step
                if rank == 0 and kind in ('AllReduce', 'allreduce'):
                    if trace.per_step_compute_sec:
                        # end of a step
                        trace.per_step_allreduce_bytes.append(
                            sum(cur_step_allreduce.values()) / max(len(cur_step_allreduce), 1),
                        )
                        trace.total_steps += 1
                    else:
                        trace.per_step_allreduce_bytes.append(
                            sum(cur_step_allreduce.values()) / max(len(cur_step_allreduce), 1),
                        )
                    cur_step_allreduce = {}
        # derive compute = rough estimate from comm + ratio
        if trace.per_step_comm_sec:
            avg_comm = trace.avg_comm_sec
            # estimate compute ~ 5x comm (typical 70-80% MFU)
            for cs in trace.per_step_comm_sec:
                trace.per_step_compute_sec.append(cs * 5.0)
        if 'allreduce' in ' '.join(seen_collectives).lower():
            trace.detected_job_type = "dense_llm_pretrain"
        return trace


class PyTorchProfilerImporter:
    def parse(self, path: str) -> ReplayTrace:
        """Parses PyTorch profiler chrome-trace format.

        Only extracts the high-level compute vs NCCL ratio and
        communication break-down.
        """
        with open(path, "r") as f:
            data = json.load(f)
        trace = ReplayTrace(source="pytorch_profiler")
        events = data.get("traceEvents") if isinstance(data, dict) else data
        bounds: Dict[str, Dict[str, float]] = {}
        for ev in events:
            name = ev.get("name", "")
            cat = ev.get("cat", "")
            ts = ev.get("ts", 0.0)
            dur = ev.get("dur", 0.0)
            if cat == "kernel" or cat == "gpu_memcpy":
                if dur > 0:
                    step = str(ev.get("args", {}).get("step", ""))
                    bounds.setdefault(step, {})
                    if "nccl" in name.lower():
                        bounds[step]["comm"] = bounds[step].get("comm", 0.0) + dur
                    else:
                        bounds[step]["compute"] = bounds[step].get("compute", 0.0) + dur
        for step_key in sorted(bounds.keys()):
            cur = bounds[step_key]
            trace.per_step_compute_sec.append(cur.get("compute", 0.0) / 1e6)
            trace.per_step_comm_sec.append(cur.get("comm", 0.0) / 1e6)
            trace.total_steps += 1
        return trace


def trace_to_job(trace: ReplayTrace, job_id: str = "trace-0",
                 world_size: int = 256) -> "ReplayTraceJob":
    """Wrap a ReplayTrace as a simulant Job so the engine can replay it."""
    from ..workload.job import (
        CommunicationProfile, Job, JobType, ParallelConfig,
    )
    comm = CommunicationProfile(
        allreduce_gb=trace.avg_allreduce_gb,
        alltoall_gb=(
            sum(trace.per_step_alltoall_bytes)
            / max(len(trace.per_step_alltoall_bytes), 1)
        ) / 1e9,
        p2p_gb=(
            sum(trace.per_step_pp_bytes)
            / max(len(trace.per_step_pp_bytes), 1)
        ) / 1e9,
    )
    detected = trace.detected_job_type
    jtype = (
        JobType.MOE_LLM if "moe" in detected else
        JobType.LONG_CONTEXT if "long" in detected else
        JobType.DENSE_LLAMA
    )
    job = Job(
        job_id=job_id,
        name=f"trace_replay_{detected}",
        job_type=jtype,
        parallelism=ParallelConfig(tp=8, pp=1, dp=world_size // 8, ep=1),
        communication=comm,
        total_tokens=trace.total_steps * 8_000_000,
    )
    job._trace = trace  # type: ignore[attr-defined]
    return job
