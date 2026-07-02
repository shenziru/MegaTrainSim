"""实验 3 —— 故障注入演示。

在 failure-aware scheduler 上逐步提高故障率，观察 JCT / slow-rank / checkpoint 开销。
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from megatrainsim.topology.cluster import Cluster, ClusterConfig
from megatrainsim.topology.network import NetworkTopology
from megatrainsim.workload.generator import JobGenerator, WorkloadMix
from megatrainsim.scheduler.failure_aware import FailureAwareScheduler
from megatrainsim.simulator.engine import SimulationEngine, SimulationConfig
from megatrainsim.metrics.recorder import MetricsRecorder
from megatrainsim.metrics.report import ReportGenerator


N_JOBS = 15
RACKS_PER_POD = 20
DURATION_SEC = 1200
STEPS_PER_JOB = 3
SEED = 0


def main() -> None:
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    rates = [0, 3, 6, 12]

    for rate in rates:
        print(f"\n===== Failure rate: {rate}/hr =====")
        cluster = Cluster(ClusterConfig(
            pods=10, racks_per_pod=RACKS_PER_POD, nodes_per_rack=12,
            devices_per_node=8, spare_nodes_per_pod=2, seed=SEED,
        ))
        net = NetworkTopology(cluster)
        jobs = JobGenerator(WorkloadMix(
            n_jobs=N_JOBS, seed=SEED,
        )).generate(duration_sec=DURATION_SEC)

        sched = FailureAwareScheduler(cluster, net)
        engine = SimulationEngine(cluster, sched, SimulationConfig(
            duration_sec=DURATION_SEC,
            failure_rate_per_hour=float(rate),
            steps_per_job=STEPS_PER_JOB,
            requeue_interval_sec=60.0,
            seed=SEED,
        ))
        t0 = time.time()
        result = engine.run(list(jobs))
        dt = time.time() - t0

        recorder = MetricsRecorder()
        recorder.record(result)

        reporter = ReportGenerator(recorder, output_dir=out_dir)
        print(reporter.text_report())
        reporter.write_json(f"failure_rate_{rate}.json")

        completed = sum(1 for j in result.jobs if j.phase.value == "completed")
        failed = sum(1 for j in result.jobs if j.phase.value == "failed")
        faults = len(result.failure_log)
        print(f"  completed={completed}/{len(jobs)} "
              f"failed={failed} faults={faults} · {dt:.1f}s")


if __name__ == "__main__":
    main()
