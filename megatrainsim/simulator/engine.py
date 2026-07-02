"""Discrete-event simulation engine.

Uses a single heap-backed priority queue for events:
  * ARRIVAL(job)   — try to admit a job
  * COMPLETE(job)  — job finished its allocated steps; release devices
  * REQUEUE(job)   — re-try a previously rejected job
  * FAILURE(event) — apply a pre-generated FailureEvent

The engine deep-copies jobs so multiple schedulers can run in parallel
without stepping on each other. Performance target: < 5 minutes for
50k-device × 50-job × 5-scheduler, in a single process.
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..topology.cluster import Cluster
from ..topology.network import NetworkTopology
from ..topology.placement import Placement
from ..comm.cost_model import CommunicationCostModel
from ..workload.job import Job, JobPhase
from ..scheduler.base import Scheduler
from .failure import FailureInjector, FailureEvent, FailureKind
from .checkpoint import CheckpointManager


@dataclass
class SimulationConfig:
    duration_sec: float = 1200.0
    failure_rate_per_hour: float = 6.0
    checkpoint_interval_sec: float = 600.0
    seed: int = 0
    steps_per_job: int = 3
    requeue_interval_sec: float = 60.0
    max_requeue_attempts: int = 50


@dataclass
class SimulationResult:
    scheduler_name: str
    jobs: List[Job] = field(default_factory=list)
    step_log: List[Dict] = field(default_factory=list)
    failure_log: List[Dict] = field(default_factory=list)
    cluster_summary: Dict = field(default_factory=dict)
    scheduler_stats: Dict = field(default_factory=dict)

    def report(self) -> Dict:
        completed = [j for j in self.jobs if j.phase == JobPhase.COMPLETED]
        failed = [j for j in self.jobs if j.phase == JobPhase.FAILED]
        jcts = [j.jct for j in completed if j.jct is not None]
        waits = [j.queue_wait for j in self.jobs if j.queue_wait is not None]
        mfus = [j.avg_mfu for j in completed if j.avg_mfu > 0]
        step_times = [j.avg_step_time for j in completed if j.avg_step_time > 0]
        return {
            "scheduler": self.scheduler_name,
            "total_jobs": len(self.jobs),
            "completed": len(completed),
            "failed": len(failed),
            "avg_jct_sec": _mean(jcts),
            "p99_jct_sec": _pct(jcts, 99),
            "avg_wait_sec": _mean(waits),
            "avg_step_sec": _mean(step_times),
            "p99_step_sec": _pct(step_times, 99),
            "p95_step_sec": _pct(step_times, 95),
            "avg_mfu": _mean(mfus),
            "total_failures": len(self.failure_log),
            "scheduler_stats": self.scheduler_stats,
        }


def _mean(xs: List[float]) -> float:
    return sum(xs) / max(len(xs), 1)


def _pct(xs: List[float], p: int) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(int(len(s) * p / 100), len(s) - 1)]


class SimulationEngine:
    def __init__(self, cluster: Cluster, scheduler: Scheduler,
                 config: SimulationConfig) -> None:
        self.cluster = cluster
        self.scheduler = scheduler
        self.config = config
        self.net = NetworkTopology(cluster)
        self.cost_model = CommunicationCostModel(cluster, self.net)
        self.failure_injector = FailureInjector(cluster, seed=config.seed)
        self.ckp_manager = CheckpointManager()
        self.rng_obj = random.Random(config.seed)
        self.now: float = 0.0
        self.step_log: List[Dict] = []
        self.failure_log: List[Dict] = []

    def run(self, jobs: List[Job]) -> SimulationResult:
        failure_events = self.failure_injector.generate(
            self.config.duration_sec, self.config.failure_rate_per_hour,
        )
        jobs_copy: List[Job] = [self._copy_job(j) for j in jobs]
        jobs_by_id: Dict[str, Job] = {j.job_id: j for j in jobs_copy}

        # event: (time, counter, type, payload)
        # type in {"arrival","complete","requeue","failure"}
        heap: List = []
        counter = 0

        def push(time: float, etype: str, payload: str) -> None:
            nonlocal counter
            # Don't push events way past duration.
            if time > self.config.duration_sec * 2 + 3600:
                return
            heapq.heappush(heap, (time, counter, etype, payload))
            counter += 1

        for j in jobs_copy:
            push(j.arrival_time, "arrival", j.job_id)
        for ev in failure_events:
            push(ev.time, "failure", str(id(ev)))  # use id as payload; we also
            # keep a global map id(ev)→ev
        ev_map = {str(id(ev)): ev for ev in failure_events}

        running: Dict[str, Job] = {}
        max_events = 500_000

        for _ in range(max_events):
            if not heap:
                break
            time, _, etype, payload = heapq.heappop(heap)
            self.now = time

            if etype == "arrival":
                j = jobs_by_id[payload]
                j.submit_time = self.now
                j.phase = JobPhase.QUEUED
                self._try_admit(j, running, push)

            elif etype == "complete":
                if payload not in running:
                    continue
                j = running.pop(payload)
                j.phase = JobPhase.COMPLETED
                j.end_time = self.now
                self.scheduler.release(j)

            elif etype == "requeue":
                if payload not in jobs_by_id:
                    continue
                j = jobs_by_id[payload]
                if j.phase != JobPhase.QUEUED:
                    continue
                rc = getattr(j, "_requeue_count", 0) + 1
                j._requeue_count = rc
                if rc > self.config.max_requeue_attempts:
                    continue
                self._try_admit(j, running, push)

            elif etype == "failure":
                ev = ev_map.get(payload)
                if ev is None:
                    continue
                self._apply_failure(ev, running)

        # Finalise remaining.
        for j in list(running.values()):
            if j.phase == JobPhase.RUNNING:
                j.phase = JobPhase.FAILED
                j.end_time = self.now

        return SimulationResult(
            scheduler_name=self.scheduler.name,
            jobs=jobs_copy,
            step_log=self.step_log,
            failure_log=self.failure_log,
            cluster_summary=self.cluster.summary(),
            scheduler_stats=dict(self.scheduler.stats),
        )

    def _try_admit(self, j: Job, running: Dict[str, Job], push) -> None:
        decision = self.scheduler.attempt(j, self.now, list(running.values()))
        if decision.admitted and decision.placement:
            j.phase = JobPhase.RUNNING
            j.start_time = self.now
            j.allocated_devices = decision.placement.device_ids
            running[j.job_id] = j
            self._record_steps(j)
            steps = self.config.steps_per_job
            total = sum(j.step_times[-steps:])
            push(self.now + total, "complete", j.job_id)
        else:
            push(self.now + self.config.requeue_interval_sec,
                 "requeue", j.job_id)

    def _record_steps(self, j: Job) -> None:
        steps = self.config.steps_per_job
        placement = Placement(job_id=j.job_id, device_ids=j.allocated_devices)
        bd = self.cost_model.estimate_step(placement, j)
        base = max(bd.step_time, 0.05)
        j._step_bd = bd  # type: ignore[attr-defined]
        for s in range(1, steps + 1):
            st = base * self.rng_obj.uniform(0.95, 1.05)
            mfu = max(0.0, min(1.0, bd.compute_sec / max(bd.step_time, 0.001)))
            j.step_times.append(st)
            j.mfus.append(mfu)
            self.step_log.append({
                "time": self.now + s * st,
                "job_id": j.job_id,
                "step": s,
                "step_time": st,
                "comm_ratio": bd.communication_ratio,
                "slow_ranks": bd.slow_rank_count,
                "mfu": mfu,
            })

    def _apply_failure(self, ev: FailureEvent, running: Dict[str, Job]) -> None:
        self.failure_log.append({
            "time": ev.time,
            "kind": ev.kind.value,
            "target": ev.target_id,
            "affected_jobs": ev.affected_job_ids,
        })
        if ev.kind == FailureKind.NODE_CRASH:
            for jid in ev.affected_job_ids:
                if jid in running:
                    j = running[jid]
                    j.fail_count += 1
                    if hasattr(self.scheduler, "recover"):
                        ok, downtime = self.scheduler.recover(
                            j, j.allocated_devices, ev.time)
                        if ok:
                            j.total_downtime_sec += downtime
                        else:
                            j.phase = JobPhase.FAILED
                            j.end_time = ev.time
                            self.scheduler.release(j)
                            running.pop(jid, None)

    @staticmethod
    def _copy_job(j: Job) -> Job:
        from ..workload.job import Job
        return Job(
            job_id=j.job_id, name=j.name, job_type=j.job_type,
            parallelism=j.parallelism, communication=j.communication,
            total_params=j.total_params, active_params=j.active_params,
            tokens_target=j.tokens_target,
            memory_per_device_gb=j.memory_per_device_gb,
            baseline_step_time_sec=j.baseline_step_time_sec,
            arrival_time=j.arrival_time, priority=j.priority,
            deadline=j.deadline, target_mfu=j.target_mfu,
            max_retries=j.max_retries,
            checkpoint_cost_sec=j.checkpoint_cost_sec,
        )
