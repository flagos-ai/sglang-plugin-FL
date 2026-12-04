# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep target-verify padding neutral when replaying MUSA Decode Graphs."""

from inspect import signature

import torch


def _capture_prepare(original, runner, size, stream_idx=None, num_tokens=None):
    result = original(runner, size, stream_idx=stream_idx, num_tokens=num_tokens)
    batch = result[0]
    if (
        not batch.forward_mode.is_target_verify()
        or batch.input_ids.device.type != "musa"
    ):
        return result

    counts = getattr(runner, "_fl_target_verify_row_counts", None)
    if counts is None:
        counts = runner._fl_target_verify_row_counts = {}
    count = counts.get(stream_idx)
    if count is None:
        count = torch.empty((), dtype=torch.int32, device=batch.input_ids.device)
        counts[stream_idx] = count
    count.fill_(batch.input_ids.shape[0])
    batch._fl_target_verify_real_rows = count
    return result


def _load_batch(original, runner, forward_batch, pp_proxy_tensors=None):
    result = original(runner, forward_batch, pp_proxy_tensors)
    counts = getattr(runner, "_fl_target_verify_row_counts", None)
    if counts and forward_batch.forward_mode.is_target_verify():
        stream_idx = None
        if runner.enable_pdmux:
            from sglang.srt.multiplex.pdmux_context import get_current_stream_idx

            stream_idx = get_current_stream_idx()
        counts[stream_idx].fill_(runner.raw_num_token)
    return result


def mask_target_verify_padding(batch, args):
    count = getattr(batch, "_fl_target_verify_real_rows", None)
    if count is None or not batch.forward_mode.is_target_verify():
        return

    q = args["q_nope"]
    rope = args["q_rope"]
    pages = args["page_table"]
    if pages.ndim != 2 or pages.shape[0] != q.shape[0]:
        raise ValueError("Expected one target-verify FA3 page-table row per query")
    active = torch.arange(q.shape[0], device=q.device, dtype=torch.int32) < count
    args["q_nope"] = torch.where(active[:, None, None], q, 0)
    if rope is not None:
        args["q_rope"] = torch.where(active[:, None, None], rope, 0)
    masked = torch.where(active[:, None], pages, -1)
    masked._fl_target_verify_padding = True
    args["page_table"] = masked


def register_target_verify_row_count(registry, hook_type):
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    target = DecodeCudaGraphRunner
    expected = {
        "capture_prepare": ("self", "size", "stream_idx", "num_tokens"),
        "load_batch": ("self", "forward_batch", "pp_proxy_tensors"),
    }
    for name, parameters in expected.items():
        fn = getattr(target, name, None)
        if fn is None or tuple(signature(fn).parameters) != parameters:
            return
    prefix = (
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner."
        "DecodeCudaGraphRunner."
    )
    registry.register(prefix + "capture_prepare", _capture_prepare, hook_type.AROUND)
    registry.register(prefix + "load_batch", _load_batch, hook_type.AROUND)
