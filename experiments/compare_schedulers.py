"""实验 1 —— 完整调度器对比（小规模，5 分钟内跑完）

默认：15 作业 × 5 调度器 × 19 440 卡集群 × 1200 秒模拟。
规模可信度足够反映调度器间的相对差异。
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from megatrainsim.topology.cluster import Cluster, ClusterConfig
from megatrainsim.topology.network import NetworkTopology
from megatrainsim.workload.generator import JobGenerator, WorkloadMix
from megatrainsim.scheduler.fifo import FIFOScheduler
from megatrainsim.scheduler.best_fit import BestFitScheduler
from megatrainsim.scheduler.topology_aware import TopologyAwareScheduler
from megatrainsim.scheduler.communication_aware import CommunicationAwareScheduler
from megatrainsim.scheduler.failure_aware import FailureAwareScheduler
from megatrainsim.simulator.engine import SimulationEngine, SimulationConfig
from megatrainsim.metrics.recorder import MetricsRecorder
from megatrainsim.metrics.report import ReportGenerator


# ---------- 实验参数 ----------
N_JOBS = 15
RACKS_PER_POD = 20          # 10 × 20 × 12 × 8 = 19 200 (+ spare ~240) ≈ 19 440
NODES_PER_RACK = 12
DEVICES_PER_NODE = 8
DURATION_SEC = 1200
STEPS_PER_JOB = 3
FAILURE_RATE_PER_HOUR = 6.0
SEED = 0
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

SCHEDULERS = [
    FIFOScheduler,
    BestFitScheduler,
    TopologyAwareScheduler,
    CommunicationAwareScheduler,
    FailureAwareScheduler,
]


def main() -> None:
    total_t0 = time.time()
    print(f"[experiment] N_JOBS={N_JOBS} RACKS_PER_POD={RACKS_PER_POD} "
          f"NODES_PER_RACK={NODES_PER_RACK} DEVICES_PER_NODE={DEVICES_PER_NODE} "
          f"DURATION={DURATION_SEC}s STEPS_PER_JOB={STEPS_PER_JOB}")

    cluster = Cluster(ClusterConfig(
        pods=10,
        racks_per_pod=RACKS_PER_POD,
        nodes_per_rack=NODES_PER_RACK,
        devices_per_node=DEVICES_PER_NODE,
        spare_nodes_per_pod=2,
        seed=SEED,
    ))
    net = NetworkTopology(cluster)
    print(f"[cluster] {cluster.total_devices} devices, "
          f"{cluster.usable_devices} usable")

    jobs = JobGenerator(WorkloadMix(
        n_jobs=N_JOBS,
        seed=SEED,
    )).generate(duration_sec=DURATION_SEC)
    print(f"[workload] {len(jobs)} jobs generated")

    recorder = MetricsRecorder()
    for sched_cls in SCHEDULERS:
        sched = sched_cls(cluster, net)
        engine = SimulationEngine(cluster, sched, SimulationConfig(
            duration_sec=DURATION_SEC,
            failure_rate_per_hour=FAILURE_RATE_PER_HOUR,
            steps_per_job=STEPS_PER_JOB,
            requeue_interval_sec=60.0,
            seed=SEED,
        ))
        t0 = time.time()
        result = engine.run(list(jobs))
        dt = time.time() - t0
        recorder.record(result)
        completed = sum(1 for j in result.jobs if j.phase.value == "completed")
        failed = sum(1 for j in result.jobs if j.phase.value == "failed")
        print(f"  [{sched_cls.__name__}] {completed}/{len(jobs)} completed, "
              f"{failed} failed · {dt:.1f}s")

    reporter = ReportGenerator(recorder, output_dir=OUTPUT_DIR)
    print()
    print(reporter.text_report())
    out_path = reporter.write_json("report.json")
    print(f"\n[WROTE] {out_path}")
    print(f"total: {time.time() - total_t0:.1f}s")


if __name__ == "__main__":
    main()
