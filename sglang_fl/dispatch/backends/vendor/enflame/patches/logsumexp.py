"""GCU300 rejects int64 triton params; fused logsumexp-topk via an int32 kernel there."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_ARCH_MAJOR_CACHE: dict = {}


def _is_gcu300(device) -> bool:
    if device.type != "gcu":
        return False
    index = device.index if device.index is not None else torch.gcu.current_device()
    if index not in _ARCH_MAJOR_CACHE:
        _ARCH_MAJOR_CACHE[index] = torch.gcu.get_device_properties(index).major
    return _ARCH_MAJOR_CACHE[index] < 4


@triton.jit
def _gcu300_row_logsumexp_topk_kernel(
    x_ptr,
    out_max_ptr,
    out_log_sum_ptr,
    top_vals_ptr,
    top_idx_ptr,
    row_stride,
    col_stride,
    num_cols,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program per row. Indices stay int32 (GCU300 has no int64 tensor
    # params); int64 is used only for address arithmetic inside the kernel.
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * row_stride
    offs_block = tl.arange(0, BLOCK_N)

    # Online max + logsumexp in fp32.
    m_i = float("-inf")
    l_i = 0.0
    for start in range(0, num_cols, BLOCK_N):
        offs = start + offs_block
        x = tl.load(base + offs * col_stride, mask=offs < num_cols, other=float("-inf")).to(tl.float32)
        blk_max = tl.max(x, axis=0)
        new_m = tl.maximum(m_i, blk_max)
        l_i = l_i * tl.exp(m_i - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
        m_i = new_m
    tl.store(out_max_ptr + row, m_i)
    tl.store(out_log_sum_ptr + row, tl.log(l_i))

    # Top-K by K sequential argmax passes. Each pass picks the largest value
    # strictly below the previous pick (or equal with a higher index), giving
    # descending values with lowest-index tie-break, no int64 sort keys.
    prev_val = float("inf")
    prev_idx = -1
    for j in tl.static_range(K):
        best_val = float("-inf")
        best_idx = 2147483647
        for start in range(0, num_cols, BLOCK_N):
            offs = start + offs_block
            x = tl.load(base + offs * col_stride, mask=offs < num_cols, other=float("-inf")).to(tl.float32)
            elig = (x < prev_val) | ((x == prev_val) & (offs > prev_idx))
            xv = tl.where(elig & (offs < num_cols), x, float("-inf"))
            bmax = tl.max(xv, axis=0)
            bidx = tl.min(tl.where(xv == bmax, offs, 2147483647), axis=0)
            better = (bmax > best_val) | ((bmax == best_val) & (bidx < best_idx))
            best_val = tl.where(better, bmax, best_val)
            best_idx = tl.where(better, bidx, best_idx)
        tl.store(top_vals_ptr + row * K + j, best_val)
        tl.store(top_idx_ptr + row * K + j, best_idx)
        prev_val = best_val
        prev_idx = best_idx


def row_logsumexp_topk_gcu(original, x, k):
    if not _is_gcu300(x.device):
        return original(x, k)
    num_rows, num_cols = x.shape
    out_max = torch.empty(num_rows, device=x.device, dtype=torch.float32)
    out_log_sum = torch.empty(num_rows, device=x.device, dtype=torch.float32)
    top_vals = torch.empty((num_rows, k), device=x.device, dtype=torch.float32)
    # GCU300 backs int64 tensors with int32; allocate int32 and store int32 to
    # avoid an int64 store overflowing the int32 slots, then relabel int64.
    top_idx = torch.empty((num_rows, k), device=x.device, dtype=torch.int32)
    if num_rows:
        _gcu300_row_logsumexp_topk_kernel[(num_rows,)](
            x,
            out_max,
            out_log_sum,
            top_vals,
            top_idx,
            x.stride(0),
            x.stride(1),
            num_cols,
            K=k,
            BLOCK_N=2048,
            num_warps=8,
        )
    return out_max, out_log_sum, top_vals, top_idx.to(torch.int64)


def patch_logsumexp():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.logsumexp.row_logsumexp_topk",
        row_logsumexp_topk_gcu,
        HookType.AROUND,
    )
