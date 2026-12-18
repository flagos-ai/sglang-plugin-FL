# Copyright (c) 2026 BAAI. All rights reserved.
"""Bridge for FLA chunk_gated_delta_rule function."""

from typing import Optional
import torch

from sglang_fl.dispatch import call_op


def chunk_gated_delta_rule_bridge(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    initial_state_indices: torch.Tensor = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    head_first: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    inplace_update: bool = True,
    chunk_indices: Optional[torch.LongTensor] = None,
    chunk_offsets: Optional[torch.LongTensor] = None,
    out: Optional[torch.Tensor] = None,
    output_indices: Optional[torch.Tensor] = None,
):
    """
    Bridge function for chunk_gated_delta_rule.

    Dispatches to backend implementations via call_op().
    Signature matches sglang.kernels.ops.attention.fla.chunk.chunk_gated_delta_rule.
    """
    # The dispatched kernels only implement ordinary prefill with cache
    # write-back. Preserve 1.0's read-only scoring, caller-owned CUDA graph
    # tables and mapped output buffers using the original (unpatched) op.
    if not inplace_update or any(
        x is not None for x in (chunk_indices, chunk_offsets, out, output_indices)
    ):
        from sglang_fl.dispatch.fla_patch import get_original

        native = get_original("chunk_gated_delta_rule")
        return native(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu_seqlens,
            head_first=head_first,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            inplace_update=inplace_update,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            out=out,
            output_indices=output_indices,
        )

    if scale is None:
        scale = k.shape[-1] ** -0.5

    return call_op(
        "chunk_gated_delta_rule",
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        head_first=head_first,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
