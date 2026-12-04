# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Route PCP activation reordering into the vendor operator when compatible."""


def _reorder(original, hidden_states, forward_batch, gathered_rows):
    from sglang.srt.layers.cp.interleave import is_interleave_extend
    from sglang.srt.runtime_context import get_parallel

    args = (hidden_states, forward_batch, gathered_rows)
    if (
        hidden_states.device.type != "musa"
        or hidden_states.ndim != 2
        or not is_interleave_extend(forward_batch)
    ):
        return original(*args)

    import torch

    from sglang_fl.dispatch import resolve_op

    cp = get_parallel().attn_cp_size
    metadata = forward_batch.attn_cp_metadata
    index = metadata.gather_index
    physical_rows = gathered_rows
    logical_rows = hidden_states.shape[0]
    if not 0 <= logical_rows <= physical_rows or cp <= 0:
        return original(*args)
    if index is None:
        if physical_rows % cp:
            return original(*args)
    elif (
        index.dtype not in (torch.int32, torch.int64)
        or index.device != hidden_states.device
        or index.shape != (logical_rows,)
        or physical_rows >= 2**31
    ):
        return original(*args)

    try:
        reorder = resolve_op("pcp_reorder_rows")
    except RuntimeError:
        return original(*args)
    return reorder(hidden_states, gathered_rows, cp, index, reverse=True)


def setup_pcp_reorder() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    module = "sglang.srt.layers.cp.interleave."
    HookRegistry.register(
        module + "cp_sequence_to_interleave_order", _reorder, HookType.AROUND
    )
