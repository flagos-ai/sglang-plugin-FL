# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Redistribute the TP head shards around the eager NoPE DSA attention call."""

from dataclasses import dataclass
from weakref import ref

import torch
import torch.distributed as dist

from .kpool_query_shard import LocalKPoolTopK


@dataclass(frozen=True)
class QueryLayout:
    split_sizes: tuple[int, ...]
    local_rows: slice | torch.Tensor
    pack_order: torch.Tensor | None
    restore_order: torch.Tensor | None
    query_offsets: torch.Tensor


def _layout(query, rank, size, layout):
    rows = query.shape[0]
    if layout == "blocks":
        width = (rows + size - 1) // size
        counts = tuple(max(0, min(width, rows - peer * width)) for peer in range(size))
        begin = rank * width
        local = slice(begin, begin + counts[rank])
        pack = restore = None
    else:
        counts = tuple((rows + size - 1 - peer) // size for peer in range(size))
        by_rank = tuple(
            torch.arange(peer, rows, size, device=query.device) for peer in range(size)
        )
        local = by_rank[rank]
        pack = torch.cat(by_rank)
        restore = torch.argsort(pack)
    offsets = torch.arange(counts[rank] + 1, dtype=torch.int32, device=query.device)
    return QueryLayout(counts, local, pack, restore, offsets)


def _rows(tensor, selection):
    if isinstance(selection, slice):
        return tensor[selection]
    return tensor.index_select(0, selection)


def _gather_heads(query, plan, group, local_count):
    size = len(plan.split_sizes)
    heads, dim = query.shape[1:]
    if plan.pack_order is None:
        send = query.contiguous()
    else:
        send = query.index_select(0, plan.pack_order)
    recv = query.new_empty((size * local_count, heads, dim))
    dist.all_to_all_single(
        recv, send, [local_count] * size, list(plan.split_sizes), group=group
    )
    return (
        recv.view(size, local_count, heads, dim)
        .transpose(0, 1)
        .flatten(1, 2)
        .contiguous()
    )


def _restore_heads(output, plan, group, total_queries, local_heads):
    size = len(plan.split_sizes)
    local_count, _, dim = output.shape
    send = (
        output.reshape(local_count, size, local_heads, dim).transpose(0, 1).contiguous()
    )
    send = send.view(size * local_count, local_heads, dim)
    recv = output.new_empty((total_queries, local_heads, dim))
    dist.all_to_all_single(
        recv, send, list(plan.split_sizes), [local_count] * size, group=group
    )
    return (
        recv if plan.restore_order is None else recv.index_select(0, plan.restore_order)
    )


def forward_query_parallel_dsa(
    backend, metadata, args, *, layout, minimum_rows, remap=None
):
    """Use query parallelism after the existing packed-KV prefill branch."""
    from sglang.srt.distributed.parallel_state import get_tp_group

    query, kv = args["q_nope"], args["kv_cache"]
    forward = backend._forward_fa3
    page_table = args["page_table"]

    def dense_pages():
        pages = (
            page_table.materialize()
            if isinstance(page_table, LocalKPoolTopK)
            else page_table
        )
        return pages if remap is None else remap(pages)

    if (
        query.dtype != torch.bfloat16
        or query.ndim != 3
        or query.shape[1:] != (8, 512)
        or query.shape[0] < minimum_rows
        or kv.shape[-1] != 512
        or args["v_head_dim"] != 512
        or args["max_seqlen_q"] != 1
        or args["page_table"].shape[0] != query.shape[0]
        or args["cache_seqlens"].numel() < query.shape[0]
    ):
        return forward(**dict(args, page_table=dense_pages()))

    tp = get_tp_group()
    if tp.world_size != 8 or tp.device_group is None:
        return forward(**dict(args, page_table=dense_pages()))

    total_queries, local_heads, _ = query.shape
    stream = torch.musa.current_stream(query.device).musa_stream
    key = query.device, stream, total_queries, layout
    cached = getattr(backend, "_fl_dsa_query_layout", None)
    if cached is None or cached[0]() is not metadata or cached[1] != key:
        plan = _layout(query, tp.rank_in_group, tp.world_size, layout)
        cached = (ref(metadata), key, plan)
        backend._fl_dsa_query_layout = cached
    plan = cached[2]
    if not all(plan.split_sizes):
        return forward(**dict(args, page_table=dense_pages()))

    local_lengths = _rows(args["cache_seqlens"][:total_queries], plan.local_rows)
    k_offsets = torch.nn.functional.pad(
        torch.cumsum(local_lengths, dim=0, dtype=torch.int32), (1, 0)
    )
    if (
        isinstance(page_table, LocalKPoolTopK)
        and layout == "blocks"
        and page_table.group is tp.device_group
        and page_table.size == tp.world_size
        and page_table.width == (total_queries + tp.world_size - 1) // tp.world_size
    ):
        pages = page_table.block(local_lengths.numel())
        if remap is not None:
            pages = remap(pages)
    else:
        pages = _rows(dense_pages(), plan.local_rows)
    local = dict(
        args,
        page_table=pages,
        cache_seqlens=local_lengths,
        cu_seqlens_q=plan.query_offsets,
        cu_seqlens_k=k_offsets,
    )
    local["q_nope"] = _gather_heads(query, plan, tp.device_group, local_lengths.numel())
    attended = forward(**local)
    result = _restore_heads(attended, plan, tp.device_group, total_queries, local_heads)
    return result
