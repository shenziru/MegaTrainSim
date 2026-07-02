"""Side-channel metric recorder.

Each simulation step logs a record. At the end we aggregate cluster,
job, comm, and scheduler metrics per design.md Section 三.
"""

from __future__ import annotations

from typing import Dict, List

import polars as pl

from ..simulator.engine import SimulationResult
from ..workload.job import JobPhase


class MetricsRecorder:
    def __init__(self) -> None:
        self.results: Dict[str, SimulationResult] = {}

    def record(self, result: SimulationResult) -> None:
        self.results[result.scheduler_name] = result

    def job_dataframe(self, scheduler: str) -> pl.DataFrame:
        r = self.results[scheduler]
        rows = [j.to_dict() for j in r.jobs]
        return pl.DataFrame(rows)

    def step_dataframe(self, scheduler: str) -> pl.DataFrame:
        r = self.results[scheduler]
        return pl.DataFrame(r.step_log)

    def failure_dataframe(self, scheduler: str) -> pl.DataFrame:
        r = self.results[scheduler]
        return pl.DataFrame(r.failure_log)

    def cluster_metrics(self, scheduler: str) -> Dict[str, float]:
        r = self.results[scheduler]
        completed = sum(1 for j in r.jobs if j.phase == JobPhase.COMPLETED)
        running = sum(1 for j in r.jobs if j.phase == JobPhase.RUNNING)
        total = r.cluster_summary.get("total", 1)
        allocated = r.cluster_summary.get("allocated", 0)
        return {
            "gpu_total": float(total),
            "gpu_allocated": float(allocated),
            "gpu_allocation_rate": allocated / total,
            "job_completed": float(completed),
            "job_running": float(running),
            "fault_count": len(r.failure_log),
        }

    def job_metrics(self, scheduler: str) -> Dict[str, float]:
        r = self.results[scheduler]
        completed = [j for j in r.jobs if j.phase == JobPhase.COMPLETED]
        if not completed:
            return {}
        jcts = [j.jct for j in completed if j.jct is not None]
        waits = [j.queue_wait for j in r.jobs if j.queue_wait is not None]
        mfus = [j.avg_mfu for j in completed]
        steps = [j.avg_step_time for j in completed]
        return {
            "jct_mean": _mean(jcts),
            "jct_p99": _pct(jcts, 99),
            "wait_mean": _mean(waits),
            "mfu_mean": _mean(mfus),
            "step_mean": _mean(steps),
            "step_p99": _pct(steps, 99),
            "step_p95": _pct(steps, 95),
        }

    def scheduler_metrics(self, scheduler: str) -> Dict[str, float]:
        r = self.results[scheduler]
        return {
            "admitted": r.scheduler_stats.get("admitted", 0),
            "rejected": r.scheduler_stats.get("rejected", 0),
            "preempted": r.scheduler_stats.get("preempted", 0),
        }

    def compare(self) -> pl.DataFrame:
        rows: List[Dict] = []
        for sched, r in self.results.items():
            rows.append({
                "scheduler": sched,
                **self.cluster_metrics(sched),
                **{f"job_{k}": v for k, v in self.job_metrics(sched).items()},
                **{f"sched_{k}": v for k, v in self.scheduler_metrics(sched).items()},
            })
        return pl.DataFrame(rows)


def _mean(xs):
    return sum(xs) / max(len(xs), 1)


def _pct(xs, p):
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[int(len(s) * p / 100)]
