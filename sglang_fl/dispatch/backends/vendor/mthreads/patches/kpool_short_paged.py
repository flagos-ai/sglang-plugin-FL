# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import weakref

# Frozen attention metadata remains live for the owning graph. Release its
# output buffers when the backend retires that metadata.
_workspaces = {}


def _workspace(owner):
    identity = id(owner)
    entry = _workspaces.get(identity)
    if entry is None or entry[0]() is not owner:
        def release(ref):
            current = _workspaces.get(identity)
            if current is not None and current[0] is ref:
                _workspaces.pop(identity)

        entry = (weakref.ref(owner, release), {})
        _workspaces[identity] = entry
    return entry[1]


def short_paged_topk_on_musa(original, indexer, metadata, device):
    import torch
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import TopkTransformMethod

    from ._short_paged_indices import write_short_paged_indices

    if (
        torch.device(device).type != "musa"
        or getattr(metadata, "topk_transform_method", None) != TopkTransformMethod.PAGED
    ):
        return original(indexer, metadata, device)
    owner = metadata.attn_metadata
    table = owner.page_table_1
    lengths = metadata.get_seqlens_expanded()
    rows = metadata.get_token_to_batch_idx()
    if (
        table is None or rows is None or table.ndim != 2 or table.shape[1] == 0
        or table.dtype != torch.int32
        or lengths.ndim != 1 or lengths.dtype != torch.int32
        or rows.shape != lengths.shape or rows.dtype not in (torch.int32, torch.int64)
        or not (table.device == rows.device == lengths.device == torch.device(device))
        or indexer.index_topk <= 0 or indexer.index_kpool <= 0
    ):
        return original(indexer, metadata, device)

    physical = envs.SGLANG_DSA_FUSE_TOPK.get() and not metadata.force_unfused_topk
    count, topk = lengths.numel(), indexer.index_topk
    width = topk + indexer.index_kpool - 1
    key = (
        table.device, tuple(table.shape), table.stride(), rows.stride(), lengths.stride(),
        count, topk, width, physical,
    )
    workspace = _workspace(owner)
    with torch.musa.device(table.device):
        output = workspace.get(key)
        if output is None:
            if torch.musa.is_current_stream_capturing():
                raise RuntimeError("Short PAGED KPool indices must be warmed before capture")
            output = workspace[key] = torch.empty(
                (count, width), dtype=torch.int32, device=table.device,
            )
        return write_short_paged_indices(
            table, rows, lengths, topk, output, physical=physical,
        )
