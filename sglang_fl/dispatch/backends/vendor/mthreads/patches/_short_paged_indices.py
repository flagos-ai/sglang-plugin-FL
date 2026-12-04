# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl

__all__ = ["write_short_paged_indices"]


@triton.jit
def _gather_full_paged_indices(
    table,
    row_map,
    lengths,
    out,
    table_row_stride: tl.constexpr,
    table_col_stride: tl.constexpr,
    table_width: tl.constexpr,
    batches: tl.constexpr,
    row_stride: tl.constexpr,
    length_stride: tl.constexpr,
    topk: tl.constexpr,
    output_width: tl.constexpr,
    physical: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    request = tl.load(row_map + row * row_stride).to(tl.int64)
    length = tl.load(lengths + row * length_stride)
    valid = (
        (request >= 0)
        & (request < batches)
        & (col < table_width)
        & (col < topk)
        & (col < length)
    )
    if physical:
        index = tl.load(
            table + request * table_row_stride + col * table_col_stride, valid, -1
        )
    else:
        index = tl.where(valid, col, -1)
    tl.store(out + row * output_width + col, index, col < output_width)


def write_short_paged_indices(table, row_map, lengths, topk, out, *, physical):
    """Write every visible index plus KPool padding for short PAGED rows."""
    if lengths.numel():
        _gather_full_paged_indices[(lengths.numel(), triton.cdiv(out.shape[1], 256))](
            table,
            row_map,
            lengths,
            out,
            *table.stride(),
            table.shape[1],
            table.shape[0],
            row_map.stride(0),
            lengths.stride(0),
            topk,
            out.shape[1],
            physical,
            num_warps=4,
            num_stages=1,
        )
    return out
