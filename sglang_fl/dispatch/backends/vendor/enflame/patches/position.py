"""GCU: flagtree d8ca7a9e aborts in compute_position_kernel; use the community torch fallback."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def compute_position_gcu(
    original,
    attn_backend,
    extend_prefix_lens,
    extend_seq_lens,
    extend_seq_lens_sum,
):
    from sglang.srt.model_executor.forward_batch_info import compute_position_torch

    return compute_position_torch(extend_prefix_lens, extend_seq_lens)


def patch_compute_position():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.model_executor.forward_batch_info.compute_position",
        compute_position_gcu,
        HookType.AROUND,
    )
