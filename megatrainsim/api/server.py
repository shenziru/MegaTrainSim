"""FastAPI server exposing simulation & dashboard data.

Primary endpoints:
  * GET  /cluster/summary
  * GET  /cluster/topology
  * GET  /jobs
  * GET  /jobs/{id}/placement
  * GET  /schedulers/compare
  * POST /experiment/run        (body=experiment config)
  * GET  /metrics/prometheus    (raw prom-format text)
  * GET  /dashboard/...         (static dashboard assets)
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..topology.cluster import Cluster, ClusterConfig
from ..topology.network import NetworkTopology
from ..topology.placement import explain_placement
from ..workload.generator import JobGenerator, WorkloadMix
from ..workload.job import Job, JobType
from ..scheduler.base import Scheduler
from ..scheduler.fifo import FIFOScheduler
from ..scheduler.best_fit import BestFitScheduler
from ..scheduler.topology_aware import TopologyAwareScheduler
from ..scheduler.communication_aware import CommunicationAwareScheduler
from ..scheduler.failure_aware import FailureAwareScheduler
from ..simulator.engine import SimulationEngine, SimulationConfig, SimulationResult
from ..metrics.recorder import MetricsRecorder
from ..metrics.report import ReportGenerator


# Global in-memory store (single-process prototype)
STORE: Dict = {}


class ExperimentRequest(BaseModel):
    duration_sec: int = 1800
    failure_rate_per_hour: int = 6
    n_jobs: int = 50
    schedulers: List[str] = ["fifo", "best_fit", "topology_aware",
                             "communication_aware", "failure_aware"]
    workload_mix: Optional[Dict] = None
    cluster_pods: int = 10
    racks_per_pod: int = 20   # fewer racks for a responsive demo
    nodes_per_rack: int = 8
    devices_per_node: int = 8


def _make_scheduler(name: str, cluster: Cluster,
                    net: NetworkTopology) -> Scheduler:
    if name == "fifo":
        return FIFOScheduler(cluster, net)
    if name == "best_fit":
        return BestFitScheduler(cluster, net)
    if name == "topology_aware":
        return TopologyAwareScheduler(cluster, net)
    if name == "communication_aware":
        return CommunicationAwareScheduler(cluster, net)
    if name == "failure_aware":
        return FailureAwareScheduler(cluster, net)
    raise ValueError(f"unknown scheduler: {name}")


def _build_jobs(mix: WorkloadMix) -> List[Job]:
    gen = JobGenerator(mix)
    return gen.generate(duration_sec=1800.0)


def _run_experiment(req: ExperimentRequest) -> Dict:
    cluster_config = ClusterConfig(
        pods=req.cluster_pods,
        racks_per_pod=req.racks_per_pod,
        nodes_per_rack=req.nodes_per_rack,
        devices_per_node=req.devices_per_node,
    )
    cluster = Cluster(cluster_config)
    net = NetworkTopology(cluster)
    mix = WorkloadMix(n_jobs=req.n_jobs, seed=0)
    jobs = _build_jobs(mix)

    recorder = MetricsRecorder()
    sched_results: Dict[str, SimulationResult] = {}
    decision_logs: Dict[str, List[str]] = {}
    for sname in req.schedulers:
        sched = _make_scheduler(sname, cluster, net)
        engine = SimulationEngine(
            cluster=cluster, scheduler=sched,
            config=SimulationConfig(
                duration_sec=req.duration_sec,
                failure_rate_per_hour=req.failure_rate_per_hour,
            ),
        )
        result = engine.run(list(jobs))  # pass a copy per scheduler
        recorder.record(result)
        sched_results[sname] = result
        # Capture explaining lines
        decision_log: List[str] = []
        for j in result.jobs:
            if j.allocated_devices:
                expl = (
                    f"Job {j.job_id} allocated {j.allocated_devices[:4]}... "
                    f"phase={j.phase.value}, jct_s={j.jct:.1f}" if j.jct is not None else
                    f"Job {j.job_id} allocated, phase={j.phase.value}"
                )
                decision_log.append(expl)
        decision_logs[sname] = decision_log

    out_dir = os.path.abspath("outputs")
    reporter = ReportGenerator(recorder, output_dir=out_dir)
    reporter.write_json(name="report.json")
    text = reporter.text_report()
    STORE["last_result"] = {
        "schedulers": {
            s: recorder.job_metrics(s) for s in req.schedulers
        },
        "text_report": text,
        "cluster": cluster.summary(),
    }
    return STORE["last_result"]


def create_server() -> FastAPI:
    app = FastAPI(title="MegaTrainSim API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/cluster/summary")
    def cluster_summary():
        if "last_result" not in STORE:
            raise HTTPException(404, "Run an experiment first")
        return STORE["last_result"]["cluster"]

    @app.get("/api/cluster/topology")
    def cluster_topology():
        if "last_result" not in STORE:
            raise HTTPException(404, "Run an experiment first")
        return STORE["last_result"]["cluster"]

    @app.get("/api/schedulers/compare")
    def schedulers_compare():
        if "last_result" not in STORE:
            raise HTTPException(404, "Run an experiment first")
        return STORE["last_result"]["schedulers"]

    @app.post("/api/experiment/run")
    def experiment_run(req: ExperimentRequest):
        return _run_experiment(req)

    @app.get("/api/report")
    def report():
        if "last_result" not in STORE:
            raise HTTPException(404, "Run an experiment first")
        return {"text": STORE["last_result"]["text_report"]}

    @app.get("/api/metrics/prometheus", response_class=PlainTextResponse)
    def prometheus_metrics():
        if "last_result" not in STORE:
            return ""
        lines: List[str] = []
        sr = STORE["last_result"]
        for sched, metrics in sr["schedulers"].items():
            for k, v in metrics.items():
                try:
                    vfloat = float(v)
                except (TypeError, ValueError):
                    continue
                lines.append(f'megatrainsim_job_{k}{{scheduler="{sched}"}} {vfloat}')
        c = sr["cluster"]
        for k, v in c.items():
            try:
                vfloat = float(v)
            except (TypeError, ValueError):
                continue
            lines.append(f'megatrainsim_cluster_{k} {vfloat}')
        return "\n".join(lines) + "\n"

    # Serve dashboard assets. Resolve relative to this module rather than the
    # caller's cwd so the mount succeeds whichever directory the server is
    # launched from (and whichever entry point is used).
    pkg_root = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(pkg_root))
    dashboard_dir = os.path.join(repo_root, "outputs", "dashboard")
    if os.path.isdir(dashboard_dir):
        app.mount("/dashboard", StaticFiles(directory=dashboard_dir, html=True),
                  name="dashboard")

    return app


app = create_server()


if __name__ == "__main__":
    # Make `python -m megatrainsim.api.server` a real server, mirroring __main__.py.
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
