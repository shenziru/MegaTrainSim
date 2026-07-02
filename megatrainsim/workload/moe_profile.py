"""MoE LLM training profile.

Key properties:
  - All-to-All is the dominant communication.
  - Expert load skew causes stragglers.
  - EP group placement strongly affects performance.
"""

from __future__ import annotations

from dataclasses import dataclass

from .job import CommunicationProfile, ParallelConfig


@dataclass
class MoEProfile:
    """Mixture-of-Experts model communication sizing."""

    total_params: float
    active_params: float
    num_experts: int = 256
    experts_per_token: int = 2
    seq_len: int = 4096
    hidden_size: int = 7168
    bytes_per_param: int = 2
    expert_load_skew: float = 1.3

    def derive_communication(self, par: ParallelConfig) -> CommunicationProfile:
        # All-to-All dispatches tokens to their routed experts.
        # All-to-All volume per EP group = token_bytes * ep / ep (bidirectional)
        token_bytes = self.seq_len * self.hidden_size * self.bytes_per_param  # per-step
        # Each token sent to `experts_per_token` experts; dispatch / combine both ways
        alltoall_gb_per_rank = (token_bytes * self.experts_per_token * 2) / 1e9
        # Divide by EP group size since tokens are partitioned
        alltoall_gb = alltoall_gb_per_rank / max(par.ep, 1)

        # TP (inside each expert fc layers)
        grad_bytes = self.active_params * self.bytes_per_param
        tp_allreduce_gb = 2.0 * grad_bytes / max(par.tp, 1) / 1e9

        # PP P2P: moving hidden states between pipeline stages
        p2p_gb = 2.0 * token_bytes / max(par.pp, 1) / 1e9 * max(par.pp - 1, 0)

        # DP ReduceScatter (ZeRO)
        dp_reducescatter_gb = grad_bytes / max(par.dp, 1) / 1e9

        return CommunicationProfile(
            allreduce_gb=tp_allreduce_gb,
            reducescatter_gb=dp_reducescatter_gb,
            allgather_gb=dp_reducescatter_gb,
            alltoall_gb=alltoall_gb,
            p2p_gb=p2p_gb,
            expert_load_skew=self.expert_load_skew,
        )

    def effective_step_time(self, base_step: float, skew: float) -> float:
        """Slowest expert dominates the step."""
        return base_step * max(skew, 1.0)
