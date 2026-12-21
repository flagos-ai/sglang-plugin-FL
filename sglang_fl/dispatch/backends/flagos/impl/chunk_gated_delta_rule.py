# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Adapt the FlagGems-sglang forward kernel to SGLang's chunk history layout."""

from __future__ import annotations

from itertools import pairwise

import torch


def run_chunk_kernel(
    kernel,
    q,
    k,
    v,
    g,
    beta,
    scale,
    state,
    cu_seqlens,
    *,
    save_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
):
    """Return output, optional [K,V] final states and [V,K] block-entry states."""
    batch, tokens, value_heads, value_dim = v.shape
    query_heads, key_dim = q.shape[2:]
    if k.shape[2] != query_heads or query_heads <= 0 or value_heads % query_heads:
        raise ValueError("Q/K heads must match and divide the number of value heads")
    if value_heads != query_heads:
        q = q.repeat_interleave(value_heads // query_heads, dim=2)
        k = k.repeat_interleave(value_heads // query_heads, dim=2)

    bounds = [0, tokens] if cu_seqlens is None else cu_seqlens.tolist()
    if not bounds or bounds[0] != 0 or bounds[-1] != tokens:
        raise ValueError("cu_seqlens must span all packed tokens")
    lengths = [end - start for start, end in pairwise(bounds)]
    if any(length < 0 for length in lengths):
        raise ValueError("cu_seqlens must be nondecreasing")
    block_size = 64  # SGLang tracks the state entering each 64-token chunk.
    num_blocks = sum((length + block_size - 1) // block_size for length in lengths)
    history = k.new_empty((batch, num_blocks, value_heads, value_dim, key_dim))
    output = torch.empty_like(v)
    if state is None:
        num_sequences = batch if cu_seqlens is None else len(lengths)
        state = v.new_zeros(
            (num_sequences, value_heads, key_dim, value_dim), dtype=torch.float32
        )
    else:
        state = state.transpose(-1, -2).float().contiguous()
    final_state = torch.empty_like(state) if save_final_state else None

    # Dense requests share the token axis. Packed requests have independent boundaries.
    block_index = 0
    for seq, (start, end) in enumerate(pairwise(bounds)):
        rows = slice(None) if cu_seqlens is None else slice(seq, seq + 1)
        block_state = state[rows]
        for pos in range(start, end, block_size):
            span = slice(pos, min(pos + block_size, end))
            history[:, block_index].copy_(block_state.transpose(-1, -2))
            block_output, block_state = kernel(
                q=q[:, span].contiguous(),
                k=k[:, span].contiguous(),
                v=v[:, span].contiguous(),
                g=g[:, span].contiguous(),
                beta=beta[:, span].contiguous(),
                scale=scale,
                initial_state=block_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            output[:, span].copy_(block_output)
            block_index += 1
        if final_state is not None:
            final_state[rows].copy_(block_state)
    return output, final_state, history
