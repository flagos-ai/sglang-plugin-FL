"""Dispatch the fused indices at the segmented MUSA Decode Graph replay entry."""

import logging
import os

import torch

from flaggems_sglang.ops.ocr_rswa_replay_indices import graph_buffers, update_replay_indices


LOG = logging.getLogger(__name__)
VERIFY_WARMUP = os.getenv("SGLANG_FL_OCR_RSWA_VERIFY_WARMUP") == "1"


def compatible(metadata, pool, slots, lengths, prompts):
    if pool.ndim != 2 or pool.dtype != torch.int32 or pool.device.type != "musa" or pool.stride(1) != 1:
        return False
    if slots.ndim != 1 or slots.shape != lengths.shape or prompts.shape != (pool.shape[0],):
        return False
    if (slots.dtype not in (torch.int32, torch.int64) or lengths.dtype not in (torch.int32, torch.int64)
            or prompts.dtype != torch.int64 or metadata.window != 128 or metadata.tail_bound != 192):
        return False
    prefix, tail, prefix_lens, tail_lens = graph_buffers(metadata)
    if prefix.ndim != 2 or prefix.shape[1] != 512 or pool.shape[1] < 32768:
        return False
    capacity = prefix.shape[0]
    if (slots.numel() > capacity or tail.shape != (capacity, metadata.tail_bound)
            or prefix_lens.shape != (capacity,) or tail_lens.shape != (capacity,)):
        return False
    return all(t.device == pool.device and t.is_contiguous() for t in (slots, lengths, prompts)) and all(
        t.device == pool.device and t.dtype == torch.int32 and t.is_contiguous()
        for t in (prefix, tail, prefix_lens, tail_lens)
    )


def around_replay(original, backend, forward_batch, in_capture=False):
    if (in_capture or forward_batch.spec_info is not None
            or not forward_batch.forward_mode.is_decode_or_idle()):
        return original(backend, forward_batch, in_capture=in_capture)
    size = forward_batch.batch_size
    metadata, pool, prompts = backend.segments, backend.req_to_token, backend.graph_prompt_by_slot
    slots = forward_batch.req_pool_indices[:size]
    lengths = forward_batch.seq_lens[:size]
    if not compatible(metadata, pool, slots, lengths, prompts):
        return original(backend, forward_batch, in_capture=in_capture)

    update_replay_indices(metadata, pool, slots, lengths, prompts)
    if size == metadata.prefix_pages.shape[0] and not getattr(metadata, "_ocr_rswa_full_replay_checked", False):
        if VERIFY_WARMUP:
            buffers = graph_buffers(metadata)
            fused = tuple(tensor.clone() for tensor in buffers)
            metadata.update(pool, slots, lengths, prompts)
            if not all(torch.equal(left, right) for left, right in zip(fused, buffers)):
                raise RuntimeError("OCR R-SWA replay metadata differs from the native update")
            LOG.info("OCR R-SWA fused replay warmup exact batch=%d", size)
        else:
            LOG.info("OCR R-SWA fused replay active batch=%d", size)
        metadata._ocr_rswa_full_replay_checked = True


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    target = ("sglang.srt.hardware_backend.musa.attention.unlimited_segmented_backend."
              "UnlimitedSegmentedBackend.init_forward_metadata_out_graph")
    HookRegistry.register(target, around_replay, HookType.AROUND)
