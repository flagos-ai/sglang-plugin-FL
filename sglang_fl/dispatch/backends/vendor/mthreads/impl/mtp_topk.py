# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic routing for the MUSA 256-expert softmax gate."""

import torch
import triton
import triton.language as tl


@triton.jit
def _top8_kernel(
    scores, weights, ids, row_stride: tl.constexpr, col_stride: tl.constexpr
):
    row = tl.program_id(0)
    expert = tl.arange(0, 256)
    base = scores + row * row_stride
    values = tl.load(base + expert * col_stride)
    # Even a NaN softmax row must return eight distinct, in-range IDs.
    priority = tl.where(values != values, float("inf"), values)  # noqa: PLR0124
    eligible = tl.full((256,), True, tl.int1)
    for slot in tl.static_range(8):
        best = tl.max(tl.where(eligible, priority, -float("inf")), axis=0)
        # All TP ranks must select the same expert at a tied cutoff.
        winner = tl.min(tl.where(eligible & (priority == best), expert, 256), axis=0)
        tl.store(weights + row * 8 + slot, tl.load(base + winner * col_stride))
        tl.store(ids + row * 8 + slot, winner)
        eligible = eligible & (expert != winner)


def fused_topk_native_musa(
    hidden_states,
    gating_output,
    topk,
    renormalize,
    correction_bias=None,
    scoring_func="softmax",
):
    if (
        gating_output.device.type != "musa"
        or gating_output.ndim != 2
        or gating_output.shape[1] != 256
        or topk != 8
        or scoring_func != "softmax"
        or correction_bias is not None
    ):
        from sglang.srt.layers.moe.topk import fused_topk_torch_native

        return fused_topk_torch_native(
            hidden_states,
            gating_output,
            topk,
            renormalize,
            correction_bias,
            scoring_func,
        )

    rows = gating_output.shape[0]
    assert hidden_states.shape[0] == rows, "Number of tokens mismatch"
    scores = gating_output.float().softmax(dim=-1)
    weights = scores.new_empty((rows, topk))
    ids = torch.empty((rows, topk), device=scores.device, dtype=torch.int64)
    if rows:
        _top8_kernel[(rows,)](scores, weights, ids, *scores.stride(), num_warps=4)
    if renormalize:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights, ids
