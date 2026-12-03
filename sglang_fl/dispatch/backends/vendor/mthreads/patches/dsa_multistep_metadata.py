# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Use the DSA replay metadata copy supported on MUSA."""

from functools import wraps


def apply_musa_dsa_multistep_metadata_patch() -> None:
    from sglang.srt.layers.attention.dsa_backend import (
        DeepseekSparseAttnMultiStepBackend,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    original = DeepseekSparseAttnMultiStepBackend.init_forward_metadata_out_graph
    if getattr(original, "_flagos_musa_metadata_copy", False):
        return

    @wraps(original)
    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        if in_capture or self.speculative_num_steps <= 3:
            return original(self, forward_batch, in_capture=in_capture)

        first = self.attn_backends[0]
        if first.experimental_kpool_metadata_fusion:
            return original(self, forward_batch, in_capture=in_capture)

        bs = forward_batch.batch_size
        mode = ForwardMode.DECODE
        precomputed = first._precompute_replay_metadata(
            bs=bs,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            seq_lens_cpu=forward_batch.seq_lens_cpu,
            forward_mode=mode,
        )
        # The CUDA multi-backend JIT requires nvcc. SGLang's replay copy for
        # one backend already handles the device, KPool, and buffer lifetime.
        for backend in self.attn_backends[: self.speculative_num_steps - 1]:
            backend.init_forward_metadata_replay_cuda_graph_from_precomputed(
                bs=bs,
                precomputed=precomputed,
                forward_mode=mode,
            )

    init_forward_metadata_out_graph._flagos_musa_metadata_copy = True
    DeepseekSparseAttnMultiStepBackend.init_forward_metadata_out_graph = (
        init_forward_metadata_out_graph
    )
