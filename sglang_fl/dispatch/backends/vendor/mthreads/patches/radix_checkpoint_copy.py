# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["length", "stride"])
def _copy_indices(Indices, Output, length, stride, BLOCK: tl.constexpr):
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = columns < length
    values = tl.load(Indices + columns.to(tl.int64) * stride, mask=valid, other=0)
    tl.store(Output + columns, values.to(tl.int64), mask=valid)


def copy_checkpoint_prefix(cache, indices: torch.Tensor, length: int) -> torch.Tensor:
    """Copy request-pool indices into storage owned by the radix tree."""
    if (
        indices.device.type != "musa"
        or not cache.tree_core.is_eagle
        or indices.ndim != 1
        or indices.dtype not in (torch.int32, torch.int64)
        or length < 0
    ):
        return indices[:length].to(dtype=torch.int64, copy=True)

    length = min(length, indices.numel())
    out = torch.empty(length, dtype=torch.int64, device=indices.device)
    if length:
        block = 1024
        _copy_indices[(triton.cdiv(length, block),)](
            indices, out, length, indices.stride(0), block, num_warps=4
        )
    return out
