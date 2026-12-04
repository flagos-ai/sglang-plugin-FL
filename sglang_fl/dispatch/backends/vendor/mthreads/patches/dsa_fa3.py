# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from weakref import ref

import torch

from sglang_fl.dispatch import resolve_op

from ._function_patch import install_body_patch, install_body_patches
from .dsa_fa3_slot_plan import build_dsa_fa3_slot_plan, remap_dsa_fa3_slots
from .dsa_query_parallel import forward_query_parallel_dsa
from .kpool_query_shard import LocalKPoolTopK
from .nextn_prefill_tail import _plan_for, forward_tail_dsa
from .target_verify_padding import (
    mask_target_verify_padding,
    register_target_verify_row_count,
)


def _uses_packed_nope(backend, cache, q_nope, page_size):
    width = q_nope.shape[-1]
    return (
        backend.dsa_kv_cache_store_fp8
        and cache.device.type == "musa"
        and cache.dtype == torch.float8_e4m3fn
        and page_size == 1
        and width in (256, 512)
        and cache.shape[-1] == width + width // 128 * 4
    )


def _gather_for_graph(
    backend, cache, pages, width, dequantize, *, zero_invalid_slots=False
):
    count = pages.numel()
    workspaces = getattr(backend, "_fl_fa3_workspaces", None)
    if workspaces is None:
        workspaces = backend._fl_fa3_workspaces = {}
    stream = torch.musa.current_stream(cache.device).musa_stream
    key = (cache.device, width, pages.dtype, stream)
    capturing = torch.musa.is_current_stream_capturing()
    buffers = workspaces.get(key)
    if buffers is None or buffers[0].shape[0] < count:
        if capturing:
            raise RuntimeError("FA3 gather workspace must be warmed before capture")
        buffers = (
            torch.empty((count, 1, width), dtype=torch.bfloat16, device=cache.device),
            torch.empty((count,), dtype=pages.dtype, device=pages.device),
        )
        workspaces[key] = buffers
    if capturing:
        # Captured launches must keep their addresses when eager demand grows.
        owners = getattr(backend, "_fl_fa3_graph_buffers", None)
        if owners is None:
            owners = backend._fl_fa3_graph_buffers = {}
        owners.setdefault(buffers[0].data_ptr(), buffers)
    values, dense = buffers
    values = values[:count]
    dense = dense[:count].view_as(pages)
    kwargs = {"zero_invalid_slots": True} if zero_invalid_slots else {}
    dequantize(cache, pages, output=values, dense_page_table=dense, **kwargs)
    dense._fl_fa3_dense_map = True
    return values, dense


def _forward_fa3(
    original,
    backend,
    q_rope,
    kv_cache,
    v_head_dim,
    q_nope,
    page_table,
    cache_seqlens,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    sm_scale,
    logit_cap,
    page_size,
):
    if q_nope.device.type == "musa" and q_nope.shape[0] == 0:
        return torch.empty_like(q_nope)

    if _uses_packed_nope(backend, kv_cache, q_nope, page_size):
        dequantize = resolve_op("dequantize_dsa_fa3_kv")
        if page_table.numel() < kv_cache.shape[0]:
            kv_cache, page_table = _gather_for_graph(
                backend,
                kv_cache,
                page_table.contiguous(),
                q_nope.shape[-1],
                dequantize,
                zero_invalid_slots=getattr(
                    page_table, "_fl_target_verify_padding", False
                ),
            )
        else:
            slots = torch.arange(
                kv_cache.shape[0], dtype=page_table.dtype, device=page_table.device
            )
            kv_cache = dequantize(kv_cache, slots)
    return original(
        backend,
        q_rope,
        kv_cache,
        v_head_dim,
        q_nope,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        sm_scale,
        logit_cap,
        page_size,
    )


def _forward_logical_draft_rows(backend, batch, metadata, args):
    if not batch.forward_mode.is_draft_extend_v2():
        return None
    plan = getattr(metadata, "kpool_write_plan", None)
    if plan is None:
        return None

    query = args["q_nope"]
    real = plan.req.numel() * plan.num_draft_tokens
    physical = query.shape[0]
    if not 0 < real < physical:
        return None
    pages = args["page_table"]
    if isinstance(pages, LocalKPoolTopK):
        pages = pages.materialize()
    lengths = args["cache_seqlens"]
    cu_q, cu_k = args["cu_seqlens_q"], args["cu_seqlens_k"]
    rope = args["q_rope"]
    if (
        args["max_seqlen_q"] != 1
        or pages.shape[0] not in (real, physical)
        or lengths.shape[0] not in (real, physical)
        or cu_q.shape[0] not in (real + 1, physical + 1)
        or cu_k.shape[0] not in (real + 1, physical + 1)
        or (rope is not None and rope.shape[0] != physical)
    ):
        raise ValueError("Incompatible DSA draft-extend row metadata")

    result = backend._forward_fa3(
        **dict(
            args,
            q_nope=query[:real],
            q_rope=None if rope is None else rope[:real],
            page_table=pages[:real],
            cache_seqlens=lengths[:real],
            cu_seqlens_q=cu_q[: real + 1],
            cu_seqlens_k=cu_k[: real + 1],
        )
    )
    if result.shape[0] != real:
        raise RuntimeError("DSA draft-extend returned an unexpected row count")
    return torch.cat((result, result.new_zeros((physical - real, *result.shape[1:]))))


def _forward_fa3_extend(backend, batch, metadata, **args):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    logical = _forward_logical_draft_rows(backend, batch, metadata, args)
    if logical is not None:
        return logical

    cache = args["kv_cache"]
    pages = args["page_table"]
    query = args["q_nope"]
    table = metadata.page_table_1
    lengths = metadata.cache_seqlens_int32
    capacity = cache.shape[0]
    if (
        _uses_packed_nope(backend, cache, query, args["page_size"])
        and query.shape[0] > 0
        and batch.forward_mode is ForwardMode.EXTEND
        and backend.dsa_index_kpool > 1
        and backend.dcp_size == 1
        and backend.hisparse_coordinator is None
        and backend._kv_shard_pool is None
        and table is not None
        and table.shape[0] == lengths.numel()
        and (pages.numel() >= capacity or table.numel() + 1 < pages.numel())
        and not torch.musa.is_current_stream_capturing()
    ):
        # P's breakable graph executes DSA attention in an eager segment.
        # Its metadata owner is refreshed before each replay, and shared by layers.
        cached = getattr(backend, "_fl_fa3_compact_layout", None)
        if cached is None or cached[0]() is not metadata or cached[1] != capacity:
            plan = build_dsa_fa3_slot_plan(table, lengths, capacity)
            cached = (ref(metadata), capacity, plan)
            backend._fl_fa3_compact_layout = cached
        slots, inverse, active_count = cached[2]
        args["kv_cache"] = resolve_op("dequantize_dsa_fa3_kv")(
            cache,
            slots,
            active_count=active_count,
        )
        if isinstance(pages, LocalKPoolTopK):
            if _plan_for(batch, query) is None:
                return forward_query_parallel_dsa(
                    backend,
                    metadata,
                    args,
                    layout="blocks",
                    minimum_rows=4096,
                    remap=lambda rows: remap_dsa_fa3_slots(rows, inverse),
                )
            pages = pages.materialize()
        args["page_table"] = remap_dsa_fa3_slots(pages, inverse)
        tail = forward_tail_dsa(backend, batch, args)
        if tail is not None:
            return tail
        return forward_query_parallel_dsa(
            backend,
            metadata,
            args,
            layout="blocks",
            minimum_rows=4096,
        )
    if isinstance(pages, LocalKPoolTopK):
        args["page_table"] = pages.materialize()
    if _uses_packed_nope(backend, cache, query, args["page_size"]):
        mask_target_verify_padding(batch, args)
    tail = forward_tail_dsa(backend, batch, args)
    if tail is not None:
        return tail
    return backend._forward_fa3(**args)


def _route_fa3_extend(body, callback):
    matches = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "self._forward_fa3"
        and not node.value.args
    ]
    if len(matches) != 1:
        return False
    call = matches[0].value
    call.func = ast.Name(id=callback, ctx=ast.Load())
    call.args = [
        ast.Name(id=arg, ctx=ast.Load())
        for arg in ("self", "forward_batch", "metadata")
    ]
    return True


def _select_pcp_page_table_rows(body, callback):
    original = ast.parse("page_table[bs_idx, :max_seqlen_k]", mode="eval").body
    expected = ast.dump(original)
    matches = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "page_table"
        and ast.dump(node.value) == expected
    ]
    if len(matches) != 1:
        return False
    matches[0].value = ast.parse(
        f"{callback}(page_table[:, :max_seqlen_k], 0, bs_idx)",
        mode="eval",
    ).body
    return True


def _trim_fa3_decode_rows(batch, metadata, backend, q_nope, q_rope, topk_indices):
    from sglang.srt.layers.attention.dsa_backend import _trim_trtllm_decode_dp_padding

    padding_mode = batch.dp_padding_mode
    if (
        backend == "fa3"
        and q_nope.device.type == "musa"
        and (padding_mode is not None and padding_mode.is_max_len())
    ):
        planned_rows = metadata.page_table_1.shape[0]
        if batch._original_batch_size == planned_rows < q_nope.shape[0]:
            q_nope, topk_indices, pad = _trim_trtllm_decode_dp_padding(
                q_nope, topk_indices, planned_rows
            )
            return q_nope, q_rope[:planned_rows], topk_indices, pad
    return q_nope, q_rope, topk_indices, 0


def _route_fa3_decode_padding(body, callback):
    gather_points = [
        index
        for index, node in enumerate(body)
        if isinstance(node, ast.If)
        and ast.unparse(node)
        == (
            "if topk_indices is not None:\n"
            "    topk_indices = self._pad_topk_indices(topk_indices, q_nope.shape[0])"
        )
    ]
    returns = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "self._forward_fa3"
    ]
    if len(gather_points) != 1 or len(returns) != 1:
        return False
    body[gather_points[0] : gather_points[0]] = ast.parse(
        "q_nope, q_rope, topk_indices, _fl_decode_pad = "
        f"{callback}(forward_batch, metadata, dsa_impl, q_nope, q_rope, topk_indices)"
    ).body
    result = returns[0]
    result.value = ast.Call(
        func=ast.Name(id="_restore_trtllm_decode_dp_padding", ctx=ast.Load()),
        args=[result.value, ast.Name(id="_fl_decode_pad", ctx=ast.Load())],
        keywords=[],
    )
    return True


def _clamp_non_dense_pages(page_table):
    if getattr(page_table, "_fl_fa3_dense_map", False):
        return page_table
    return page_table.clamp(min=0)


def _route_kpool_page_clamp(body, callback):
    matches = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Assign)
        and ast.unparse(node) == "page_table = page_table.clamp(min=0)"
    ]
    if len(matches) != 1:
        return False
    matches[0].value = ast.parse(f"{callback}(page_table)", mode="eval").body
    return True


def apply_dsa_fa3_patches() -> None:
    from inspect import signature

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    try:
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
    except ModuleNotFoundError as exc:
        if exc.name != "sglang.srt.layers.attention.dsa_backend":
            raise
        return

    target = DeepseekSparseAttnBackend
    if tuple(signature(target._forward_fa3).parameters) != (
        "self",
        "q_rope",
        "kv_cache",
        "v_head_dim",
        "q_nope",
        "page_table",
        "cache_seqlens",
        "cu_seqlens_q",
        "cu_seqlens_k",
        "max_seqlen_q",
        "sm_scale",
        "logit_cap",
        "page_size",
    ):
        return
    if install_body_patches(
        (
            (target.forward_extend, _route_fa3_extend, _forward_fa3_extend),
            (target._forward_fa3, _route_kpool_page_clamp, _clamp_non_dense_pages),
        )
    ):
        register_target_verify_row_count(HookRegistry, HookType)
        HookRegistry.register(
            "sglang.srt.layers.attention.dsa_backend."
            "DeepseekSparseAttnBackend._forward_fa3",
            _forward_fa3,
            HookType.AROUND,
        )
    # PCP owns a local request subset. Slice columns first to avoid routing
    # the combined advanced index through a non-power-of-two device arange.
    install_body_patch(
        target.init_forward_metadata,
        _select_pcp_page_table_rows,
        torch.index_select,
    )
    if {"_trim_trtllm_decode_dp_padding", "_restore_trtllm_decode_dp_padding"} <= set(
        target.forward_decode.__globals__
    ):
        install_body_patch(
            target.forward_decode, _route_fa3_decode_padding, _trim_fa3_decode_rows
        )
