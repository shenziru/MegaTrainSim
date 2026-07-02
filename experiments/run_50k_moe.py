"""实验 2 —— 全规模 50k 集群 + MoE 作业（用于 README 里的"大数"）

规模同 design.md: pods=10, racks_per_pod=50 → 50 080 device。
默认 n_jobs=50、duration_sec=3600，单 scheduler 几分钟，完整对比 20+ min。
建议：在验证性跑动用 experiments/compare_schedulers.py 即可；确认结论后再用本脚本跑一次大数。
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


N_JOBS = 50
PODS = 10
RACKS_PER_POD = 50
NODES_PER_RACK = 12
DEVICES_PER_NODE = 8
DURATION_SEC = 3600
STEPS_PER_JOB = 3
SEED = 0

SCHEDULERS = [
    FIFOScheduler,
    BestFitScheduler,
    TopologyAwareScheduler,
    CommunicationAwareScheduler,
    FailureAwareScheduler,
]


def main() -> None:
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    total_t0 = time.time()
    print(f"[big-experiment] {PODS}×{RACKS_PER_POD}×{NODES_PER_RACK}×{DEVICES_PER_NODE}"
          f" cluster, {N_JOBS} jobs, duration={DURATION_SEC}s")

    cluster = Cluster(ClusterConfig(
        pods=PODS, racks_per_pod=RACKS_PER_POD,
        nodes_per_rack=NODES_PER_RACK, devices_per_node=DEVICES_PER_NODE,
        spare_nodes_per_pod=2, seed=SEED,
    ))
    net = NetworkTopology(cluster)
    print(f"[cluster] {cluster.total_devices} devices, "
          f"{cluster.usable_devices} usable")

    jobs = JobGenerator(WorkloadMix(n_jobs=N_JOBS, seed=SEED)).generate(DURATION_SEC)

    recorder = MetricsRecorder()
    for sched_cls in SCHEDULERS:
        sched = sched_cls(cluster, net)
        engine = SimulationEngine(cluster, sched, SimulationConfig(
            duration_sec=DURATION_SEC, steps_per_job=STEPS_PER_JOB,
            failure_rate_per_hour=6.0, requeue_interval_sec=60.0, seed=SEED,
        ))
        t0 = time.time()
        result = engine.run(list(jobs))
        dt = time.time() - t0
        recorder.record(result)
        completed = sum(1 for j in result.jobs if j.phase.value == "completed")
        print(f"  [{sched_cls.__name__}] {completed}/{len(jobs)} completed · {dt:.1f}s")

    reporter = ReportGenerator(recorder, output_dir=out_dir)
    reporter.write_json("report_50k.json")
    print(f"\n[total {time.time()-total_t0:.1f}s] wrote outputs/report_50k.json")


if __name__ == "__main__":
    main()
