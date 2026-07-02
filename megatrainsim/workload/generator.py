"""YAML-driven workload generator & synthetic workload mix."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional

from .job import (
    CommunicationProfile, Job, JobType, ParallelConfig,
)
from .llm_profile import DenseLLMProfile, LongContextProfile
from .moe_profile import MoEProfile


@dataclass
class WorkloadMix:
    """Probabilistic mix to generate a batch of jobs."""
    n_jobs: int = 200
    seed: int = 0
    # Probability of each job type
    weights: dict = field(default_factory=lambda: {
        JobType.DENSE_LLAMA: 0.30,
        JobType.MOE_LLM: 0.40,
        JobType.LONG_CONTEXT: 0.15,
        JobType.INFERENCE: 0.15,
    })


# Canonical job templates used when generating synthetic workloads.
TEMPLATES = {
    JobType.DENSE_LLAMA: [
        {
            "name": "llama-70B-pretrain",
            "total_params": 7e10,
            "seq_len": 8192,
            "parallelism": {"tp": 8, "pp": 4, "dp": 4, "ep": 1},
            "priority": 2,
            "memory_per_device_gb": 80,
        },
        {
            "name": "llama-405B-pretrain",
            "total_params": 4.05e11,
            "seq_len": 8192,
            "parallelism": {"tp": 8, "pp": 8, "dp": 8, "ep": 1},
            "priority": 3,
            "memory_per_device_gb": 80,
        },
    ],
    JobType.MOE_LLM: [
        {
            "name": "moe-1k-medium",
            "total_params": 5.6e11,
            "active_params": 3.5e10,
            "num_experts": 128,
            "experts_per_token": 2,
            "seq_len": 4096,
            # 1024-GPU job (good for both 20k & 50k clusters)
            "parallelism": {"tp": 8, "pp": 4, "ep": 16, "dp": 2},
            "expert_skews": [1.0, 1.5, 3.0],
            "priority": 3,
            "memory_per_device_gb": 120,
        },
        {
            "name": "moe-2k-large",
            "total_params": 1.1e12,
            "active_params": 4.8e10,
            "num_experts": 256,
            "experts_per_token": 2,
            "seq_len": 4096,
            # 2048-GPU job
            "parallelism": {"tp": 8, "pp": 4, "ep": 32, "dp": 2},
            "expert_skews": [1.0, 1.5, 3.0],
            "priority": 3,
            "memory_per_device_gb": 120,
        },
        {
            "name": "moe-4k-big",
            "total_params": 1.6e12,
            "active_params": 4.8e10,
            "num_experts": 256,
            "experts_per_token": 2,
            "seq_len": 4096,
            # 4096-GPU job — stress placement a 20k cluster
            "parallelism": {"tp": 8, "pp": 8, "ep": 64, "dp": 1},
            "expert_skews": [1.0, 1.5, 3.0],
            "priority": 3,
            "memory_per_device_gb": 120,
        },
        {
            "name": "mixtral-8x22b-finetune",
            "total_params": 1.76e11,
            "active_params": 4.4e10,
            "num_experts": 8,
            "experts_per_token": 2,
            "seq_len": 8192,
            # 256-GPU job
            "parallelism": {"tp": 8, "pp": 2, "ep": 8, "dp": 2},
            "expert_skews": [1.0, 1.2],
            "priority": 2,
            "memory_per_device_gb": 80,
        },
    ],
    JobType.LONG_CONTEXT: [
        {
            "name": "longctx-7B-codegen",
            "total_params": 7e9,
            "seq_len": 256_000,
            "parallelism": {"tp": 8, "pp": 4, "sp": 8, "dp": 2, "ep": 1},
            "priority": 1,
            "memory_per_device_gb": 160,
        },
    ],
    JobType.INFERENCE: [
        {
            "name": "llama-70b-inference",
            "total_params": 7e10,
            "seq_len": 4096,
            "parallelism": {"tp": 8, "pp": 1, "dp": 1, "ep": 1},
            "priority": 4,
            "memory_per_device_gb": 80,
            "baseline_step_time_sec": 0.25,
        },
    ],
}


class JobGenerator:
    def __init__(self, mix: Optional[WorkloadMix] = None) -> None:
        self.mix = mix or WorkloadMix()
        self.rng = random.Random(self.mix.seed)

    @classmethod
    def from_mix(cls, mix: WorkloadMix) -> "JobGenerator":
        return cls(mix)

    def generate(self, duration_sec: float = 3600.0) -> List[Job]:
        types = list(self.mix.weights.keys())
        probs = [self.mix.weights[t] for t in types]
        jobs: List[Job] = []
        for i in range(self.mix.n_jobs):
            jtype = self.rng.choices(types, probs, k=1)[0]
            template = self.rng.choice(TEMPLATES[jtype])
            par = ParallelConfig(
                tp=template["parallelism"].get("tp", 1),
                pp=template["parallelism"].get("pp", 1),
                dp=template["parallelism"].get("dp", 1),
                ep=template["parallelism"].get("ep", 1),
                sp=template["parallelism"].get("sp", 1),
            )
            skews = template.get("expert_skews", [1.0])
            skew = self.rng.choice(skews) if jtype == JobType.MOE_LLM else 1.0
            comm = self._derive_comm(jtype, template, par, skew)
            job = Job(
                job_id=f"job-{i:04d}",
                name=template["name"],
                job_type=jtype,
                parallelism=par,
                communication=comm,
                total_params=template["total_params"],
                active_params=template.get("active_params", 0),
                tokens_target=template.get("tokens_target", 1e13),
                memory_per_device_gb=template.get("memory_per_device_gb", 80),
                baseline_step_time_sec=template.get("baseline_step_time_sec", 2.0),
                arrival_time=float(self.rng.uniform(0, duration_sec)),
                priority=template.get("priority", 0),
                target_mfu=template.get("target_mfu", 0.5),
            )
            jobs.append(job)
        jobs.sort(key=lambda x: x.arrival_time)
        return jobs

    def _derive_comm(self, jtype: JobType, template: dict,
                     par: ParallelConfig, skew: float) -> CommunicationProfile:
        if jtype == JobType.DENSE_LLAMA:
            p = DenseLLMProfile(
                total_params=template["total_params"],
                seq_len=template.get("seq_len", 8192),
            )
            return p.derive_communication(par)
        if jtype == JobType.LONG_CONTEXT:
            p = LongContextProfile(
                total_params=template["total_params"],
                seq_len=template.get("seq_len", 256_000),
            )
            return p.derive_communication(par)
        if jtype == JobType.MOE_LLM:
            p = MoEProfile(
                total_params=template["total_params"],
                active_params=template.get("active_params", 0),
                num_experts=template.get("num_experts", 256),
                experts_per_token=template.get("experts_per_token", 2),
                seq_len=template.get("seq_len", 4096),
                expert_load_skew=skew,
            )
            return p.derive_communication(par)
        if jtype == JobType.INFERENCE:
            # Inference: mostly single-job, low comm
            return CommunicationProfile(allreduce_gb=5.0, p2p_gb=0.0)
        return CommunicationProfile()
