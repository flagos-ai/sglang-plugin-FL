# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-side planning of request slots for the MUSA DSA FA3 adapter."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["table_width", "capacity"])
def _mark_reachable_slots(
    table,
    lengths,
    marks,
    table_width,
    capacity,
    stride_row: tl.constexpr,
    stride_column: tl.constexpr,
    stride_length: tl.constexpr,
    block: tl.constexpr,
):
    request = tl.program_id(0)
    column = tl.program_id(1) * block + tl.arange(0, block)
    length = tl.load(lengths + request * stride_length)
    valid = (column < length) & (column < table_width)
    slot = tl.load(table + request * stride_row + column * stride_column, valid, 0)
    writable = valid & (slot >= 0) & (slot < capacity)
    tl.atomic_or(marks + slot, 1, mask=writable, sem="relaxed")


@triton.jit(do_not_specialize=["capacity"])
def _compact_reachable_slots(
    marks, offsets, slots, active_count, capacity, block: tl.constexpr
):
    physical = tl.program_id(0) * block + tl.arange(0, block)
    valid = physical < capacity
    marked = tl.load(marks + physical, valid, 0) != 0
    prefix = tl.load(offsets + physical, valid, 0)
    dense = prefix - 1
    tl.store(slots + dense, physical, marked)
    tl.store(offsets + physical, tl.where(marked, dense, -1), valid)
    tl.store(
        active_count + tl.zeros((block,), tl.int32), prefix, physical == capacity - 1
    )


def build_dsa_fa3_slot_plan(table, lengths, capacity):
    """Build a fixed-capacity compact slot map from a device request page table.

    Slot zero is reserved. The returned scalar lives on the device, so graph
    replay can change which slots are reachable without rebuilding tensors.
    """
    if capacity <= 0 or lengths.shape != table.shape[:1] or table.ndim != 2:
        raise ValueError("Expected a request page table with a nonempty slot pool")
    rows, width = table.shape
    marks = torch.zeros(capacity, device=table.device, dtype=torch.int32)
    marks[:1].fill_(1)
    if rows and width:
        _mark_reachable_slots[(rows, triton.cdiv(width, 512))](
            table,
            lengths,
            marks,
            width,
            capacity,
            *table.stride(),
            lengths.stride(0),
            512,
            num_warps=4,
        )
    inverse = torch.cumsum(marks, dim=0, dtype=torch.int32)
    slots = torch.empty(
        min(table.numel() + 1, capacity), device=table.device, dtype=torch.int32
    )
    active_count = torch.empty(1, device=table.device, dtype=torch.int32)
    _compact_reachable_slots[(triton.cdiv(capacity, 512),)](
        marks,
        inverse,
        slots,
        active_count,
        capacity,
        512,
        num_warps=4,
    )
    return slots, inverse, active_count


@triton.jit(do_not_specialize=["count", "capacity"])
def _remap_slots(pages, inverse, output, count, capacity, block: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    slot = tl.load(pages + row, row < count, other=-1).to(tl.int64)
    mapped = tl.load(
        inverse + tl.maximum(slot, 0),
        (row < count) & (slot < capacity),
        other=-1,
    )
    tl.store(output + row, mapped, row < count)


def remap_dsa_fa3_slots(page_table, inverse):
    """Map physical pages to compact addresses, treating padding as slot zero."""
    page_table = page_table.contiguous()
    output = torch.empty_like(page_table)
    if page_table.numel():
        _remap_slots[(triton.cdiv(page_table.numel(), 512),)](
            page_table,
            inverse,
            output,
            page_table.numel(),
            inverse.numel(),
            512,
            num_warps=4,
        )
    return output
