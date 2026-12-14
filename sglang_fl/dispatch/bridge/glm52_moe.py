# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.2 MUSA routes for expert routing, reordering and FP8 quantization."""

import math
import os

import torch

from .glm52_cache import _same_musa
from .glm52_grouped_gemm import masked_grouped_gemm, prefill_grouped_gemm


_FP8 = torch.float8_e4m3fn
_INDEX_TYPES = (torch.int32, torch.int64)


def _invoke(name, backend, implementation, *args, **kwargs):
    if torch.autograd._profiler_enabled():
        with torch.profiler.record_function(f"glm52_moe::{name}::{backend}"):
            return implementation(*args, **kwargs)
    return implementation(*args, **kwargs)


def _row_matrix(tensor, shape, dtype):
    return tensor.shape == shape and tensor.dtype == dtype and tensor.stride(1) == 1


def ep_scatter(
    original, recv_x, recv_x_scale, recv_topk, num_recv_tokens_per_expert,
    expert_start_loc, output_tensor, output_tensor_scale, m_indices, output_index,
    scale_ue8m0=False,
):
    args = (
        recv_x, recv_x_scale, recv_topk, num_recv_tokens_per_expert, expert_start_loc,
        output_tensor, output_tensor_scale, m_indices, output_index,
    )
    rows = recv_x.shape[0] if recv_x.ndim == 2 else 0
    padded_rows = m_indices.numel()
    if (
        recv_x_scale is None or scale_ue8m0 or not _same_musa(*args)
        or not rows or not padded_rows or padded_rows % 256
        or not _row_matrix(recv_x, (rows, 6144), _FP8)
        or not _row_matrix(output_tensor, (padded_rows, 6144), _FP8)
        or not _row_matrix(recv_x_scale, (rows, 48), torch.float32)
        or not _row_matrix(output_tensor_scale, (padded_rows, 48), torch.float32)
        or recv_topk.dtype not in _INDEX_TYPES
        or not _row_matrix(recv_topk, (rows, 8), recv_topk.dtype)
        or not _row_matrix(output_index, (rows, 8), recv_topk.dtype)
        or m_indices.ndim != 1 or m_indices.dtype != torch.int32 or not m_indices.is_contiguous()
        or any(
            t.shape != (32,) or t.dtype != torch.int32 or not t.is_contiguous()
            for t in (num_recv_tokens_per_expert, expert_start_loc)
        )
    ):
        return _invoke("ep_scatter", "native", original, *args, scale_ue8m0=scale_ue8m0)

    from sglang.srt.layers import deep_gemm_wrapper

    if deep_gemm_wrapper.DEEPGEMM_BLOCK_M != 256:
        return _invoke("ep_scatter", "native", original, *args, scale_ue8m0=scale_ue8m0)

    from flaggems_sglang import glm52_ep_scatter as flagos

    _invoke(
        "ep_scatter", "flagos", flagos, recv_x, recv_x_scale, recv_topk,
        num_recv_tokens_per_expert, expert_start_loc, output_tensor,
        output_tensor_scale, m_indices, output_index,
    )


def ep_gather(original, input_tensor, recv_topk_ids, recv_topk_weight, input_index, output_tensor):
    args = input_tensor, recv_topk_ids, recv_topk_weight, input_index, output_tensor
    rows = output_tensor.shape[0] if output_tensor.ndim == 2 else 0
    padded_rows = input_tensor.shape[0] if input_tensor.ndim == 2 else 0
    if (
        not _same_musa(*args) or not rows or not padded_rows
        or not _row_matrix(input_tensor, (padded_rows, 6144), torch.bfloat16)
        or not _row_matrix(output_tensor, (rows, 6144), torch.bfloat16)
        or recv_topk_ids.dtype not in _INDEX_TYPES
        or not _row_matrix(recv_topk_ids, (rows, 8), recv_topk_ids.dtype)
        or not _row_matrix(input_index, (rows, 8), recv_topk_ids.dtype)
        or not _row_matrix(recv_topk_weight, (rows, 8), torch.float32)
    ):
        return _invoke("ep_gather", "native", original, *args)

    from flaggems_sglang import glm52_ep_gather as flagos

    _invoke("ep_gather", "flagos", flagos, *args)


def prefill_group_quant(
    original, x, x_q, x_s, group_size, eps, bit8_min, bit8_max, column_major_scales,
    scale_tma_aligned, scale_ue8m0, fuse_silu_and_mul=False, masked_m=None,
):
    args = (
        x, x_q, x_s, group_size, eps, bit8_min, bit8_max, column_major_scales,
        scale_tma_aligned, scale_ue8m0, fuse_silu_and_mul, masked_m,
    )
    rows, width = x.shape if x.ndim == 2 else (0, 0)
    supported_shape = (rows, width) == (2048, 6144) or (
        width == 2048 and 1024 <= rows <= 40960 and rows % 256 == 0
    )
    if (
        not supported_shape or not _same_musa(x, x_q, x_s)
        or x.dtype != torch.bfloat16 or x_q.dtype != _FP8 or x_s.dtype != torch.float32
        or any(not t.is_contiguous() for t in (x, x_q, x_s))
        or x_q.numel() != x.numel() or x_s.numel() != x.numel() // 128
        or group_size != 128 or (bit8_min, bit8_max) != (-448.0, 448.0)
        or column_major_scales or scale_tma_aligned or scale_ue8m0
        or fuse_silu_and_mul or masked_m is not None
        or os.environ.get("SGLANG_DISABLE_DSV4_MUSA_PREFILL_FP8_QUANT") == "1"
    ):
        return _invoke("prefill_group_quant", "native", original, *args)

    from flaggems_sglang import glm52_prefill_group_quant

    _invoke("prefill_group_quant", "flagos", glm52_prefill_group_quant, x, x_q, x_s, eps)
    return True


def masked_swiglu_quant(
    original, input, output, output_scale, quant_group_size, masked_m,
    scale_ue8m0=False, transposed=False, swiglu_limit=None,
):
    args = (
        input, output, output_scale, quant_group_size, masked_m,
        scale_ue8m0, transposed, swiglu_limit,
    )
    experts, rows, width = input.shape if input.ndim == 3 else (0, 0, 0)
    if (
        (experts, width) != (32, 4096) or not rows
        or not _same_musa(input, output, output_scale, masked_m)
        or input.dtype != torch.bfloat16 or output.dtype != _FP8
        or output.shape != (experts, rows, 2048)
        or output_scale.shape != (experts, rows, 16) or output_scale.dtype != torch.float32
        or masked_m.shape != (experts,) or masked_m.dtype != torch.int32
        or any(not t.is_contiguous() for t in (input, output, output_scale, masked_m))
        or quant_group_size != 128 or scale_ue8m0 or transposed
        or (swiglu_limit is not None and not math.isfinite(swiglu_limit))
    ):
        return _invoke("masked_swiglu_quant", "native", original, *args)

    from flaggems_sglang import glm52_masked_swiglu_quant

    _invoke(
        "masked_swiglu_quant", "flagos", glm52_masked_swiglu_quant,
        input, output, output_scale, masked_m, swiglu_limit,
    )


def fused_gate(
    original, input, bias, num_expert_group, topk_group, topk, num_fused_shared_experts,
    routed_scaling_factor, renormalize, apply_routed_scaling_factor_on_output,
    num_token_non_padded=0, static_index_map=None, dynamic_index_map=None,
    dynamic_index_map_valid=None, random_index=None, num_physical_experts=0, map_policy=0,
):
    args = (
        input, bias, num_expert_group, topk_group, topk, num_fused_shared_experts,
        routed_scaling_factor, renormalize, apply_routed_scaling_factor_on_output,
        num_token_non_padded, static_index_map, dynamic_index_map,
        dynamic_index_map_valid, random_index, num_physical_experts, map_policy,
    )
    rows, experts = input.shape if input.ndim == 2 else (0, 0)
    if (
        not rows or experts != 256 or bias.shape != (experts,) or not _same_musa(input, bias)
        or input.dtype != torch.float32 or bias.dtype != torch.float32
        or not input.is_contiguous() or not bias.is_contiguous()
        or (num_expert_group, topk_group) != (1, 1)
        or num_fused_shared_experts not in (0, 1) or topk != 8 + num_fused_shared_experts
        or not math.isfinite(routed_scaling_factor) or routed_scaling_factor <= 0
        or num_token_non_padded != 0 or num_physical_experts != 0 or map_policy != 0
        or any(t is not None for t in (static_index_map, dynamic_index_map, dynamic_index_map_valid, random_index))
    ):
        return _invoke("fused_gate", "native", original, *args)

    from flaggems_sglang import glm52_fused_gate

    return _invoke(
        "fused_gate", "flagos", glm52_fused_gate, input, bias, topk,
        routed_scaling_factor, renormalize, apply_routed_scaling_factor_on_output,
    )


MOE_ROUTES = {
    "prefill_grouped_gemm": (
        "sglang.srt.layers.deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig",
        prefill_grouped_gemm,
        "glm52_grouped_gemm",
    ),
    "masked_grouped_gemm": (
        "sglang.srt.layers.deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked",
        masked_grouped_gemm,
        "glm52_grouped_gemm",
    ),
    "ep_scatter": ("sglang.srt.layers.moe.ep_moe.kernels.ep_scatter", ep_scatter, "glm52_moe_local"),
    "ep_gather": ("sglang.srt.layers.moe.ep_moe.kernels.ep_gather", ep_gather, "glm52_moe_local"),
    "prefill_group_quant": (
        "sglang.srt.layers.quantization.fp8_kernel._try_musa_prefill_per_token_group_quant_8bit",
        prefill_group_quant,
        "glm52_moe_local",
    ),
    "masked_swiglu_quant": (
        "sglang.srt.layers.moe.ep_moe.kernels.silu_and_mul_masked_post_quant_dsv4_fwd",
        masked_swiglu_quant,
        "glm52_moe_local",
    ),
    "fused_gate": ("sglang.srt.layers.moe.topk.mate_moe_fused_gate", fused_gate, "glm52_moe_local"),
}


def register_moe_routes():
    selected = {
        name.strip() for name in os.environ.get("SGLANG_FL_GLM52_MOE_OPS", "").split(",")
        if name.strip()
    }
    if not selected:
        return
    if unknown := selected.difference(MOE_ROUTES):
        raise ValueError(f"Unknown GLM-5.2 MoE operators: {', '.join(sorted(unknown))}")

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    module_list = os.environ.get("FLAGGEMS_SGLANG_OP_MODULES", "")
    modules = [name.strip() for name in module_list.split(",") if name.strip()]
    for name, (target, hook, module) in MOE_ROUTES.items():
        if name in selected:
            HookRegistry.register(target, hook, HookType.AROUND)
            modules.append(module)
    if module_list.strip():
        os.environ["FLAGGEMS_SGLANG_OP_MODULES"] = ",".join(dict.fromkeys(modules))
