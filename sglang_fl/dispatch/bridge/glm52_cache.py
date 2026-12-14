# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Optional GLM-5.2 position, cache, and indexing routes on MUSA."""

import os

import torch

_PAGE_SIZE = 64
_KEY_WIDTH = 128
_SCALE_BYTES = 4
_PAGE_BYTES = _PAGE_SIZE * (_KEY_WIDTH + _SCALE_BYTES)
_INTEGER_DTYPES = (torch.int32, torch.int64)


def _call(name, backend, implementation, *args, **kwargs):
    if torch.autograd._profiler_enabled():
        with torch.profiler.record_function(f"glm52_cache::{name}::{backend}"):
            return implementation(*args, **kwargs)
    return implementation(*args, **kwargs)


def _same_musa(first, *others):
    return first.device.type == "musa" and all(t.device == first.device for t in others)


def compute_position(original, extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum):
    args = (extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum)
    prefix, lengths, total = args
    if (
        not _same_musa(lengths, prefix)
        or prefix.ndim != 1
        or lengths.ndim != 1
        or prefix.dtype != torch.int32
        or lengths.dtype != torch.int32
        or prefix.numel() not in (0, lengths.numel())
        or not prefix.is_contiguous()
        or not lengths.is_contiguous()
        or type(total) is not int
        or not 0 < total < 2**31
        or not lengths.numel()
    ):
        return _call("compute_position", "native", original, *args)

    from flaggems_sglang import compute_position as flagos

    return _call("compute_position", "flagos", flagos, *args)


def _mla_rows(buffer, nope, rope, loc):
    tensors = (buffer, nope, rope)
    if not _same_musa(buffer, loc, nope, rope) or loc.ndim != 1:
        return None
    if loc.dtype not in _INTEGER_DTYPES or not loc.is_contiguous():
        return None
    if not all(t.ndim == 2 or (t.ndim == 3 and t.shape[1] == 1) for t in tensors):
        return None

    widths = tuple(t.shape[-1] for t in tensors)
    if widths not in ((576, 512, 64), (656, 528, 128)):
        return None
    if any(t.dtype != torch.uint8 for t in tensors):
        return None
    if any(t.stride(-1) != 1 or t.stride(0) < w for t, w in zip(tensors, widths)):
        return None
    if loc.numel() != nope.shape[0] or loc.numel() != rope.shape[0]:
        return None
    destination = buffer.untyped_storage().data_ptr()
    if any(t.untyped_storage().data_ptr() == destination for t in (nope, rope, loc)):
        return None

    return tuple(t.squeeze(1) if t.ndim == 3 else t for t in tensors)


def set_mla_kv_buffer(original, kv_buffer, loc, cache_k_nope, cache_k_rope, is_nextn=False):
    from sglang.srt.distributed.parallel_state import get_dcp_world_size

    rows = None
    if is_nextn or get_dcp_world_size() == 1:
        rows = _mla_rows(kv_buffer, cache_k_nope, cache_k_rope, loc)
    if rows is None:
        return _call(
            "set_mla_kv_buffer", "native", original, kv_buffer, loc,
            cache_k_nope, cache_k_rope, is_nextn=is_nextn,
        )

    from flaggems_sglang import set_mla_kv_buffer as flagos

    buffer, nope, rope = rows
    # The native launcher returns None. The FlagGems function returns the buffer.
    _call("set_mla_kv_buffer", "flagos", flagos, buffer, loc, nope, rope)


def _gather_indexer_k_scale(buf, page_indices, seq_lens, seq_len_sum):
    import flag_gems
    from flag_gems.fused.cp_gather_indexer_k_quant_cache import cp_gather_indexer_k_quant_cache

    keys = torch.empty((seq_len_sum, _KEY_WIDTH), dtype=torch.uint8, device=buf.device)
    scales = torch.empty((seq_len_sum, _SCALE_BYTES), dtype=torch.uint8, device=buf.device)
    cumulative = flag_gems.zeros((seq_lens.numel() + 1,), dtype=torch.int64, device=buf.device)
    flag_gems.cumsum_out(seq_lens, dim=0, dtype=torch.int64, out=cumulative[1:])
    # The view supplies page geometry. The K and scale regions remain separate.
    pages = buf.view(buf.shape[0], _PAGE_SIZE, _KEY_WIDTH + _SCALE_BYTES)
    cp_gather_indexer_k_quant_cache(pages, keys, scales, page_indices, cumulative)
    return keys, scales


def get_indexer_k_scale_buffer(
    original, buf, page_indices, seq_lens, seq_len_sum, max_seq_len, page_size, index_head_dim,
):
    args = (buf, page_indices, seq_lens, seq_len_sum, max_seq_len, page_size, index_head_dim)
    if (
        page_size != _PAGE_SIZE
        or index_head_dim != _KEY_WIDTH
        or not _same_musa(buf, page_indices, seq_lens)
        or buf.ndim != 2
        or buf.shape[1] != _PAGE_BYTES
        or buf.dtype != torch.uint8
        or buf.storage_offset() % _SCALE_BYTES
        or page_indices.ndim != 2
        or page_indices.dtype not in _INTEGER_DTYPES
        or seq_lens.ndim != 1
        or seq_lens.dtype not in _INTEGER_DTYPES
        or page_indices.shape[0] != seq_lens.numel()
        or not all(t.is_contiguous() for t in (buf, page_indices, seq_lens))
        or type(seq_len_sum) is not int
        or not 0 < seq_len_sum < 2**31
        or type(max_seq_len) is not int
        or not 0 < max_seq_len <= page_indices.shape[1] * page_size
    ):
        return _call("get_indexer_k_scale_buffer", "native", original, *args)

    return _call(
        "get_indexer_k_scale_buffer", "flagos", _gather_indexer_k_scale,
        buf, page_indices, seq_lens, seq_len_sum,
    )


def set_indexer_k_scale_buffer(original, buf, loc, index_k, index_k_scale, page_size):
    from sglang.srt.environ import envs

    cache_dtype = {"int8": torch.int8, "fp8": torch.float8_e4m3fn}.get(
        envs.SGLANG_DSV4_INDEX_CACHE_TYPE.get()
    )
    args = (buf, loc, index_k, index_k_scale, page_size)
    count = loc.numel()
    if (
        page_size != _PAGE_SIZE
        or not _same_musa(buf, loc, index_k, index_k_scale)
        or buf.ndim != 2
        or buf.shape[1] != _PAGE_BYTES
        or buf.dtype != torch.uint8
        or loc.ndim != 1
        or loc.dtype != torch.int64
        or not count
        or index_k.shape != (count, _KEY_WIDTH)
        or index_k.dtype != cache_dtype
        or index_k_scale.shape not in ((count,), (count, 1))
        or index_k_scale.dtype != torch.float32
        or not all(t.is_contiguous() for t in (buf, loc, index_k, index_k_scale))
        or buf.storage_offset() % 4
        or index_k.storage_offset() % 4
        or any(t.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
               for t in (loc, index_k, index_k_scale))
    ):
        return _call("set_indexer_k_scale_buffer", "native", original, *args)

    from flaggems_sglang import set_indexer_k_scale_buffer as flagos

    return _call("set_indexer_k_scale_buffer", "flagos", flagos, *args)


_INDEX_ACCESSOR = "sglang.srt.layers.attention.nsa.index_buf_accessor"
_ROUTES = {
    "compute_position": (
        "sglang.srt.model_executor.forward_batch_info.compute_position_triton",
        compute_position, "compute_position",
    ),
    "set_mla_kv_buffer": (
        "sglang.srt.mem_cache.memory_pool.set_mla_kv_buffer_triton",
        set_mla_kv_buffer, "set_mla_kv_buffer",
    ),
    "get_indexer_k_scale_buffer": (
        f"{_INDEX_ACCESSOR}._get_k_and_s_triton", get_indexer_k_scale_buffer, None,
    ),
    "set_indexer_k_scale_buffer": (
        f"{_INDEX_ACCESSOR}._set_k_and_s_triton",
        set_indexer_k_scale_buffer, "set_indexer_k_scale_buffer",
    ),
}


def _trace_native(name):
    def hook(original, *args, **kwargs):
        return _call(name, "native", original, *args, **kwargs)

    return hook


def register_cache_routes():
    selected = {
        name.strip() for name in os.environ.get("SGLANG_FL_GLM52_CACHE_OPS", "").split(",")
        if name.strip()
    }
    trace_native = os.environ.get("SGLANG_FL_GLM52_CACHE_TRACE", "").strip() == "1"
    if not selected and not trace_native:
        return

    from .glm52_cache_launchers import LAUNCH_TARGETS

    launchers = selected.intersection(LAUNCH_TARGETS)
    if unknown := selected.difference(_ROUTES, LAUNCH_TARGETS):
        raise ValueError(f"Unknown GLM-5.2 cache operators: {', '.join(sorted(unknown))}")

    # The tested image restricts discovery because unrelated modules require
    # Triton features unavailable on MUSA. Extend that list before the import.
    module_selection = os.environ.get("FLAGGEMS_SGLANG_OP_MODULES", "")
    if module_selection.strip():
        modules = [name.strip() for name in module_selection.split(",") if name.strip()]
        modules.extend(module for name, (_, _, module) in _ROUTES.items()
                       if name in selected and module)
        if launchers:
            modules.append("glm52_cache_indexing")
        os.environ["FLAGGEMS_SGLANG_OP_MODULES"] = ",".join(dict.fromkeys(modules))

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for name, (target, hook, _) in _ROUTES.items():
        if name in selected or trace_native:
            HookRegistry.register(
                target, hook if name in selected else _trace_native(name), HookType.AROUND
            )
    return launchers
