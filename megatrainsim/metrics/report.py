"""Report generator — plain-text + JSON. Keeps the codebase usable
without matplotlib so the dependency is optional.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

from .recorder import MetricsRecorder


class ReportGenerator:
    def __init__(self, recorder: MetricsRecorder, output_dir: str = "outputs") -> None:
        self.recorder = recorder
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def text_report(self) -> str:
        lines: List[str] = []
        lines.append("=" * 72)
        lines.append("MegaTrainSim — Scheduler Comparison Report")
        lines.append("=" * 72)
        for sched in self.recorder.results:
            lines.append(f"\n### Scheduler: {sched}")
            lines.append("-" * 40)
            for k, v in self.recorder.cluster_metrics(sched).items():
                lines.append(f"  cluster.{k}: {v}")
            for k, v in self.recorder.job_metrics(sched).items():
                lines.append(f"  job.{k}: {v}")
            for k, v in self.recorder.scheduler_metrics(sched).items():
                lines.append(f"  sched.{k}: {v}")
        lines.append("")
        return "\n".join(lines)

    def write_json(self, name: str = "report.json") -> str:
        out = os.path.join(self.output_dir, name)
        with open(out, "w") as f:
            json.dump(
                {sched: {
                    "cluster": self.recorder.cluster_metrics(sched),
                    "job": self.recorder.job_metrics(sched),
                    "sched": self.recorder.scheduler_metrics(sched),
                } for sched in self.recorder.results},
                f, indent=2,
            )
        return out

    def write_csv(self, scheduler: str, name: str) -> str:
        out = os.path.join(self.output_dir, f"{scheduler}_{name}.csv")
        self.recorder.step_dataframe(name).write_csv(out)
        return out

    def comparison_markdown(self) -> str:
        df = self.recorder.compare()
        return df.write_csv()
