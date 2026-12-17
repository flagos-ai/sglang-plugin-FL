# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional FP8 Indexer and sparse-attention preparation routes on GLM-5.2 MUSA."""

import logging
import os

import torch

from .glm52_cache import _same_musa


_FP8 = torch.float8_e4m3fn
_INTEGER = (torch.int32, torch.int64)
logger = logging.getLogger(__name__)


def _invoke(name, backend, implementation, *args, **kwargs):
    if torch.autograd._profiler_enabled():
        with torch.profiler.record_function(f"glm52_attention::{name}::{backend}"):
            return implementation(*args, **kwargs)
    return implementation(*args, **kwargs)


def indexer_act_quant(original, x, block_size=128, scale_fmt=None):
    if (
        x.device.type != "musa" or x.dtype != torch.bfloat16
        or x.ndim not in (2, 3) or x.shape[-1] != 128 or not x.numel()
        or not x.is_contiguous() or block_size != 128 or scale_fmt not in (None, "ue8m0")
    ):
        return _invoke("indexer_act_quant", "native", original, x, block_size, scale_fmt)
    from flaggems_sglang import indexer_act_quant as flagos

    return _invoke("indexer_act_quant", "flagos", flagos, x, scale_fmt)


def mla_qk_rope_and_quantize(original, q_nope, q_rope, k_nope, k_rope, pos_ids,
                            cos_sin_cache, is_neox, kv_lora_rank, qk_rope_head_dim):
    tensors = q_nope, q_rope, k_nope, k_rope
    rows = q_nope.shape[0] if q_nope.ndim == 3 else 0
    if (
        not _same_musa(q_nope, q_rope, k_nope, k_rope, pos_ids, cos_sin_cache)
        or any(t.dtype != torch.bfloat16 or t.ndim < 2 or t.stride(-1) != 1 for t in tensors)
        or not rows or q_nope.shape != (rows, 64, 512)
        or q_rope.shape != (rows, 64, 64)
        or k_nope.shape != (rows, 512) or k_rope.shape != (rows, 64)
        or pos_ids.shape != (rows,) or pos_ids.dtype not in _INTEGER or not pos_ids.is_contiguous()
        or cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != 64
        or cos_sin_cache.dtype != torch.float32 or not cos_sin_cache.is_contiguous()
        or type(is_neox) is not bool or kv_lora_rank != 512 or qk_rope_head_dim != 64
    ):
        return _invoke(
            "mla_qk_rope_and_quantize", "native", original, *tensors, pos_ids,
            cos_sin_cache, is_neox, kv_lora_rank, qk_rope_head_dim,
        )
    from flaggems_sglang import mla_qk_rope_and_quantize as flagos

    return _invoke(
        "mla_qk_rope_and_quantize", "flagos", flagos, *tensors, pos_ids, cos_sin_cache, is_neox,
    )


def _length_vector(tensor, rows):
    return (
        tensor.dtype == torch.int32 and tensor.is_contiguous()
        and tensor.shape in ((rows,), (rows, 1))
    )


def paged_mqa_metadata(original, context_lens, block_kv, num_mps=0, indices=None):
    if (
        context_lens.device.type != "musa" or context_lens.ndim not in (1, 2)
        or not 0 < context_lens.shape[0] <= 128
        or not _length_vector(context_lens, context_lens.shape[0])
        or block_kv != 64 or type(num_mps) is not int or num_mps < 0 or indices is not None
    ):
        return _invoke(
            "paged_mqa_metadata", "native", original, context_lens, block_kv, num_mps, indices,
        )

    from mate.deep_gemm import resolve_num_mps
    from flag_gems.ops.get_paged_mqa_logits_metadata import get_paged_mqa_logits_metadata

    return _invoke(
        "paged_mqa_metadata", "flagos", get_paged_mqa_logits_metadata,
        context_lens, block_kv, resolve_num_mps(context_lens.device, num_mps),
    )


def _contiguous(tensor, dtype):
    return tensor.dtype == dtype and tensor.is_contiguous()


def sparse_mla_scheduler(original, query, seq_lens, sparse_mla_top_k, scheduler_metadata,
                         num_splits):
    rows = query.shape[0] if query.ndim == 4 else 0
    if (
        not _same_musa(query, seq_lens, scheduler_metadata, num_splits)
        or not 0 < rows <= 64 or query.shape != (rows, 1, 64, 576)
        or not _contiguous(query, _FP8) or sparse_mla_top_k != 2048
        or seq_lens.shape != (rows,) or not _contiguous(seq_lens, torch.int32)
        or scheduler_metadata.ndim != 2 or scheduler_metadata.shape[1] != 8
        or not scheduler_metadata.shape[0] or not _contiguous(scheduler_metadata, torch.int32)
        or num_splits.shape != (rows + 1,) or not _contiguous(num_splits, torch.int32)
    ):
        return _invoke(
            "sparse_mla_scheduler", "native", original, query, seq_lens, sparse_mla_top_k,
            scheduler_metadata, num_splits,
        )
    from flaggems_sglang import sparse_mla_scheduler as flagos

    return _invoke(
        "sparse_mla_scheduler", "flagos", flagos, seq_lens, sparse_mla_top_k,
        scheduler_metadata, num_splits,
    )


def cache_page_stride_indices(original, backend, page_table):
    page_size = backend.real_page_size
    if page_size != 64 or page_table.device.type != "musa" or page_table.ndim != 2:
        return original(backend, page_table)

    width = page_table.shape[1]
    page_count = (width + page_size - 1) // page_size
    starts = getattr(backend, "_glm52_page_stride_indices", None)
    if starts is None or starts.device != page_table.device or starts.numel() < page_count:
        capacity = max(backend.req_to_token.shape[1], width)
        starts = torch.arange(0, capacity, page_size, device=page_table.device, dtype=torch.int32)
        backend._glm52_page_stride_indices = starts
        logger.info("GLM52_NSA_PAGE_INDEX_CACHE device=%s capacity=%d", starts.device, capacity)

    return page_table[:, starts[:page_count]] // page_size


ATTENTION_ROUTES = {
    "indexer_act_quant": (
        "sglang.srt.layers.attention.nsa.tilelang_kernel.act_quant", indexer_act_quant,
    ),
    "mla_qk_rope_and_quantize": (
        "sglang.srt.layers.attention.nsa_backend.mla_quantize_and_rope_for_fp8",
        mla_qk_rope_and_quantize,
    ),
    "paged_mqa_metadata": ("deep_gemm.get_paged_mqa_logits_metadata", paged_mqa_metadata),
    "sparse_mla_scheduler": (
        "mate.sparse_mla_interface._dispatch_decode_metadata", sparse_mla_scheduler,
    ),
    "cache_page_stride_indices": (
        "sglang.srt.layers.attention.nsa_backend.NativeSparseAttnBackend._transform_table_1_to_real",
        cache_page_stride_indices,
    ),
}


def register_attention_routes():
    selected = {
        name.strip() for name in os.environ.get("SGLANG_FL_GLM52_ATTENTION_OPS", "").split(",")
        if name.strip()
    }
    if not selected:
        return
    if unknown := selected.difference(ATTENTION_ROUTES):
        raise ValueError(f"Unknown GLM-5.2 attention operators: {', '.join(sorted(unknown))}")

    module_list = os.environ.get("FLAGGEMS_SGLANG_OP_MODULES", "")
    if module_list.strip() and selected.difference({"paged_mqa_metadata", "cache_page_stride_indices"}):
        modules = [name.strip() for name in module_list.split(",") if name.strip()]
        modules.append("glm52_indexer_attention")
        os.environ["FLAGGEMS_SGLANG_OP_MODULES"] = ",".join(dict.fromkeys(modules))

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for name, (target, hook) in ATTENTION_ROUTES.items():
        if name in selected:
            HookRegistry.register(target, hook, HookType.AROUND)
