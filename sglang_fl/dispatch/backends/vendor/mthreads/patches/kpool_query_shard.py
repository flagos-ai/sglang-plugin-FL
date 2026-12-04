# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shard eager KPool score and selection over the attention TP group."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor
    from torch.distributed import ProcessGroup


def query_block(rows, rank, size):
    width = (rows + size - 1) // size
    start = min(width * rank, rows)
    return slice(start, min(start + width, rows)), width


def shard_metadata(metadata, selection):
    attn = metadata.attn_metadata
    plan = attn.kpool_extend_plan
    row_ids = plan.ragged_paged_page_table_row_index
    topk_offsets = attn.topk_indices_offset
    local_plan = replace(
        plan,
        pooled_seq_lens_expanded=plan.pooled_seq_lens_expanded[selection],
        seq_lens_expanded=plan.seq_lens_expanded[selection],
        ragged_q_ks=plan.ragged_q_ks[selection],
        ragged_q_ke=plan.ragged_q_ke[selection],
        ragged_paged_page_table_row_index=(
            None if row_ids is None else row_ids[selection]
        ),
    )
    local_attn = replace(
        attn,
        kpool_extend_plan=local_plan,
        topk_indices_offset=None if topk_offsets is None else topk_offsets[selection],
    )
    return replace(metadata, attn_metadata=local_attn)


def gather_topk_rows(local, real_rows, output_rows, width, size, group):
    import torch.distributed as dist

    if local.shape[0] != width:
        padded = local.new_full((width, local.shape[1]), -1)
        padded[: local.shape[0]].copy_(local)
        local = padded
    gathered_rows = size * width
    ordered = local.new_empty((max(output_rows, gathered_rows), local.shape[1]))
    dist.all_gather_into_tensor(
        ordered[:gathered_rows], local.contiguous(), group=group
    )
    if output_rows > real_rows:
        ordered[real_rows:output_rows].fill_(-1)
    return ordered[:output_rows]


@dataclass(frozen=True)
class LocalKPoolTopK:
    """Int32 indices for this TP rank's contiguous block of query rows."""

    values: Tensor
    real_rows: int
    output_rows: int
    width: int
    size: int
    group: ProcessGroup

    @property
    def shape(self):
        return self.output_rows, self.values.shape[1]

    def numel(self):
        rows, columns = self.shape
        return rows * columns

    def materialize(self):
        return gather_topk_rows(
            self.values,
            self.real_rows,
            self.output_rows,
            self.width,
            self.size,
            self.group,
        )

    def __getitem__(self, key):
        # Stock eager attention trims TP padding before passing Q and top-k
        # together. The real rows still describe the same local range.
        if (
            isinstance(key, slice)
            and key.start in (0, None)
            and key.step in (1, None)
            and key.stop is not None
            and self.real_rows <= key.stop <= self.output_rows
        ):
            return replace(self, output_rows=key.stop)
        return self.materialize()[key]

    def block(self, count):
        if self.values.shape[0] == count:
            return self.values
        out = self.values.new_full((count, self.values.shape[1]), -1)
        out[: self.values.shape[0]].copy_(self.values)
        return out


def can_handoff_local_kpool(batch, metadata):
    import torch
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mha
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer

    if (
        batch.forward_mode is not ForwardMode.EXTEND
        or is_in_prefill_graph_scope()
        or torch.compiler.is_compiling()
        or batch.reuse_dsa_topk_indices
        or (
            batch.spec_info is not None
            and batch.spec_info.dsa_seed_topk_capture is not None
        )
        or get_global_indexer_capturer() is not None
    ):
        return False
    backend = forward_mha.resolve_attn_backend(batch)
    return (
        isinstance(backend, DeepseekSparseAttnBackend)
        and backend.forward_metadata is metadata.attn_metadata
        and backend.dsa_prefill_impl == "fa3"
        and backend.use_fused_topk
        and not backend.use_mha
        and backend.hisparse_coordinator is None
        and backend._kv_shard_pool is None
    )


def shard_ragged_kpool_queries(
    original, indexer, forward_batch, layer_id, q_fp8, weights, metadata
):
    import torch
    from sglang.srt.distributed.parallel_state import get_attn_tp_group
    from sglang.srt.runtime_context import get_parallel

    plan = metadata.attn_metadata.kpool_extend_plan
    if (
        plan is None
        or plan.cp is not None
        or q_fp8.device.type != "musa"
        or not forward_batch.forward_mode.is_extend_without_speculative()
        or torch.musa.is_current_stream_capturing()
    ):
        return original(indexer, forward_batch, layer_id, q_fp8, weights, metadata)

    parallel = get_parallel()
    group = get_attn_tp_group()
    real_rows = plan.seq_lens_expanded.shape[0]
    # Use the same starting range as the measured query-parallel attention route.
    if (
        real_rows < 4096
        or real_rows > q_fp8.shape[0]
        or parallel.attn_cp_size != 1
        or parallel.attn_dp_size != 1
        or group.world_size != 8
        or group.device_group is None
    ):
        return original(indexer, forward_batch, layer_id, q_fp8, weights, metadata)

    selection, width = query_block(real_rows, group.rank_in_group, group.world_size)
    local = original(
        indexer,
        forward_batch,
        layer_id,
        q_fp8[selection],
        weights[selection],
        shard_metadata(metadata, selection),
    )
    view = LocalKPoolTopK(
        local,
        real_rows,
        q_fp8.shape[0],
        width,
        group.world_size,
        group.device_group,
    )
    return (
        view if can_handoff_local_kpool(forward_batch, metadata) else view.materialize()
    )
