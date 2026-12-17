"""Dispatch the three-request OCR Prefill table write to its FlagTree kernel."""

import os

import torch


TARGET = "sglang.srt.mem_cache.common.write_cache_indices"
BATCH = 3


def matches(cache_locs, req_indices, prefix_lens, seq_lens, extend_lens, prefix_tensors, table):
    if (req_indices.shape != (BATCH,) or len(prefix_tensors) != BATCH or table.ndim != 2
            or table.device.type != "musa" or table.dtype != torch.int32
            or not table.is_contiguous() or cache_locs.ndim != 1):
        return False
    vectors = (req_indices, prefix_lens, seq_lens, extend_lens)
    if any(v.shape != (BATCH,) for v in vectors):
        return False
    if any(v.device != table.device or v.dtype != torch.int64 or not v.is_contiguous() or v.data_ptr() % 16
           for v in (*vectors, cache_locs)):
        return False
    if table.data_ptr() % 16 or any(
        t.ndim != 1 or t.dtype != torch.int64 or
        (t.numel() and (t.device != table.device or not t.is_contiguous()))
        for t in prefix_tensors
    ):
        return False

    from sglang.srt.server_args import get_global_server_args
    from sglang.srt.utils import support_triton

    server = get_global_server_args()
    return server.tp_size == 1 and server.ep_size == 1 and support_triton(server.attention_backend)


def run(cache_locs, req_indices, prefix_lens, seq_lens, extend_lens, prefix_tensors, table):
    from flaggems_sglang.ops.ocr_req_to_token import write_req_to_token

    prefix_ptrs = torch.tensor([t.data_ptr() for t in prefix_tensors],
                               device=table.device, dtype=torch.uint64)
    write_req_to_token(table, req_indices, prefix_ptrs, prefix_lens, seq_lens, extend_lens, cache_locs)


def around(original, out_cache_loc, req_pool_indices_tensor, req_pool_indices_cpu,
           prefix_lens_tensor, prefix_lens_cpu, seq_lens_tensor, seq_lens_cpu,
           extend_lens_tensor, extend_lens_cpu, prefix_tensors, req_to_token_pool):
    args = (out_cache_loc, req_pool_indices_tensor, prefix_lens_tensor, seq_lens_tensor,
            extend_lens_tensor, prefix_tensors, req_to_token_pool.req_to_token)
    if matches(*args):
        return run(*args)
    return original(out_cache_loc, req_pool_indices_tensor, req_pool_indices_cpu,
                    prefix_lens_tensor, prefix_lens_cpu, seq_lens_tensor, seq_lens_cpu,
                    extend_lens_tensor, extend_lens_cpu, prefix_tensors, req_to_token_pool)


def register():
    if os.getenv("SGLANG_FL_OCR_OP067") != "1":
        return

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, around, HookType.AROUND)
