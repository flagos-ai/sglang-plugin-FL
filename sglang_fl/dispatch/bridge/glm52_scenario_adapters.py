"""Candidate ATen entry adapters for the pinned GLM-5.2 MUSA runtime."""

from contextlib import contextmanager

import torch


def tensor_layout(tensor):
    return tensor.device, tensor.dtype, tuple(tensor.shape), tensor.stride()


def supports_page_table_index(self, indices):
    if (
        self.device.type != "musa"
        or self.dtype != torch.int32
        or self.ndim != 2
        or self.shape[0] != 65
        or not 1 <= self.shape[1] <= 147460
        or self.stride() != (147460, 1)
        or len(indices) != 1
    ):
        return False
    row_ids = indices[0]
    if row_ids is None or row_ids.dtype != torch.int64 or row_ids.ndim != 1:
        return False
    if not row_ids.is_contiguous() or not 1 <= row_ids.numel() <= 32:
        return False
    if row_ids.device == self.device:
        # Keep negative row IDs on device. The generic gather mishandles them.
        return (
            self.storage_offset() == row_ids.storage_offset() == 0
            and not self.is_neg() and not row_ids.is_neg()
        )
    from torch_musa.musa_graph import is_current_stream_capturing

    return (
        self.shape[1] in (4096, 4097) and row_ids.device.type == "cpu"
        and not is_current_stream_capturing()
        and all(0 <= i < self.shape[0] for i in row_ids.tolist())
    )


def page_table_index(table, indices):
    """Use FlagGems for the integer row gather at the NSA page-table call site."""
    if indices[0].device == table.device:
        from flaggems_sglang.ops.glm52_page_index import page_index

        ids = indices[0]
        if torch.autograd._profiler_enabled():
            label = f"glm52_scenario::page_index_L{table.shape[1]}_M{ids.numel()}"
            with torch.profiler.record_function(label):
                return page_index(table, ids)
        return page_index(table, ids)
    from flag_gems.ops.index import index

    return index(table, indices)


def scheduler_nonzero(mask):
    """Keep dynamic output semantics for the scheduler's eager bool[8] input."""
    from flag_gems.ops.nonzero import nonzero

    return nonzero(mask)


def supports_scheduler_nonzero(self):
    if (
        self.device.type != "musa" or self.dtype != torch.bool
        or tuple(self.shape) != (8,) or not self.is_contiguous()
    ):
        return False
    from torch_musa.musa_graph import is_current_stream_capturing

    return not is_current_stream_capturing()


def fill_inactive_rows(info, mask, fallback_row):
    """Write the scheduler's fixed-shape fallback rows in place."""
    info.copy_(torch.where(mask[:, None], fallback_row, info))
    return info


def lm_head_mm(mode):
    if mode == "musa":
        from flag_gems.runtime.backend._mthreads.ops.mm import mm
    elif mode == "generic":
        from flag_gems.ops.mm import mm
    else:
        raise ValueError(f"Unknown FlagGems mm implementation {mode!r}")
    return mm


def register_guarded(library, key, schema, is_supported, implementation):
    """Call the saved native kernel for inputs outside the selected scenario."""
    original = torch.library.get_kernel(f"aten::{schema}", key)
    counts = {"candidate": 0, "native": 0}

    def dispatch(keys, *args, **kwargs):
        if is_supported(*args, **kwargs):
            counts["candidate"] += 1
            return implementation(*args, **kwargs)
        counts["native"] += 1
        return original.call_boxed(keys, *args, **kwargs)

    library.impl(schema, dispatch, key, with_keyset=True)
    return counts


@contextmanager
def install_guarded(schema, is_supported, implementation):
    library = torch.library.Library("aten", "IMPL")
    counts = register_guarded(library, "PrivateUse1", schema, is_supported, implementation)
    try:
        yield counts
    finally:
        library._destroy()
