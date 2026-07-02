"""Dense LLM and Long-Context training job profiles.

These compute (total_params, active_params, seq_len, global_batch_tokens)
to derive per-step communication sizes.
"""

from __future__ import annotations

from dataclasses import dataclass

from .job import CommunicationProfile, JobType, ParallelConfig


@dataclass
class DenseLLMProfile:
    """Dense (non-MoE) LLM pretrain job sizing.

    Communication per step (per TP / PP / DP group):
      - TP AllReduce: ~ 2 * gradient_size   (within tp_group)
      - DP ReduceScatter: gradient_size / dp_size
      - PP P2P send/recv: activations * seq_len * hidden * 2 (in bytes)
    """

    total_params: float
    seq_len: int = 4096
    hidden_size: int = 8192
    num_layers: int = 80
    num_heads: int = 64
    vocab_size: int = 128_000
    bytes_per_param: int = 2   # bf16

    def gradient_size_bytes(self) -> float:
        return self.total_params * self.bytes_per_param

    def activation_size_bytes(self, micro_batches: int = 1) -> float:
        """Approx per-layer activation per micro-batch in bytes."""
        return 2 * self.seq_len * self.hidden_size * micro_batches * self.num_layers * 2

    def derive_communication(self, par: ParallelConfig) -> CommunicationProfile:
        grad = self.gradient_size_bytes()

        # TP AllReduce per step in GB: two reductions of grad slice
        tp_allreduce_gb = (2.0 * grad / par.tp) / 1e9  # ring: 2*(n-1)/n approx, captures full TP group

        # PP P2P: pass activations between stages
        p2p_gb = self.activation_size_bytes() / par.pp / 1e9

        # DP: reduce-scatter + all-gather for ZeRO stage 1
        dp_reducescatter_gb = grad / max(par.dp, 1) / 1e9
        dp_allgather_gb = dp_reducescatter_gb

        return CommunicationProfile(
            allreduce_gb=tp_allreduce_gb,  # aggregated by stage count
            reducescatter_gb=dp_reducescatter_gb,
            allgather_gb=dp_allgather_gb,
            p2p_gb=p2p_gb * max(par.pp - 1, 0),
        )

    def baseline_step_time(self, peak_tflops: float, global_bs: int,
                           par: ParallelConfig) -> float:
        flops_per_token = 6.0 * self.total_params
        tokens_per_step = global_bs * self.seq_len
        compute_sec = flops_per_token * tokens_per_step / (par.world_size * peak_tflops * 1e12)
        return max(compute_sec, 0.1)


@dataclass
class LongContextProfile:
    """Long-context training with sequence parallelism.

    Adds SP inside the TP group, activation pressure dominates memory.
    """

    total_params: float
    seq_len: int = 256_000
    hidden_size: int = 8192
    num_layers: int = 80
    bytes_per_param: int = 2

    def derive_communication(self, par: ParallelConfig) -> CommunicationProfile:
        grad = self.total_params * self.bytes_per_param
        # SP: ring attention → AllGather of KV chunks
        sp_allgather_gb = (2.0 * self.seq_len * self.hidden_size * self.num_layers * 2) / 1e9
        tp_allreduce_gb = 2.0 * grad / par.tp / 1e9
        p2p_gb = (2.0 * self.seq_len * self.hidden_size * 2 / par.pp / 1e9
                  * max(par.pp - 1, 0))
        return CommunicationProfile(
            allreduce_gb=tp_allreduce_gb,
            allgather_gb=sp_allgather_gb,
            p2p_gb=p2p_gb,
        )
