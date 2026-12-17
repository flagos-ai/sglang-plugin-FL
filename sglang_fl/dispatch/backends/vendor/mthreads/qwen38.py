# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MUSA launch policies scoped to Qwen3.8 target and draft forwards."""

import copy
from contextvars import ContextVar
from inspect import signature

import torch

from sglang_fl.dispatch import resolve_op

_active = ContextVar("qwen38_musa_forward", default=False)


def _forward(original, model, *args, **kwargs):
    token = _active.set(getattr(model, "_fl_qwen38", False))
    try:
        return original(model, *args, **kwargs)
    finally:
        _active.reset(token)


def _extend_gdn(original, self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
    # A peer DP group can enter target verify while this group owns zero
    # rows. Match GDNAttnBackend's zero-row layout, without touching state.
    if (
        _active.get()
        and isinstance(mixed_qkv, torch.Tensor)
        and mixed_qkv.shape[0] == 0
    ):
        return mixed_qkv.new_empty((1, 0, layer.num_v_heads, layer.head_v_dim))
    return original(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)


def _select_recurrent_launch_config_musa(
    orig_fn,
    n,
    h,
    hv,
    k,
    v,
    is_kda,
    target_verify=False,
    cache_steps=None,
):
    # Upstream defaults to (BV=32, num_warps=1) for non-SM90 devices, which
    # yields 17% occupancy and severe register spilling on MTT S5000 when
    # holding a 128x32 FP32 recurrent state tile per single warp (~817 us/layer).
    # Using num_warps=4 with BV=32 (or BV=16 for small batches) cuts 36-layer
    # MTP verify GDN latency from ~29.4 ms to ~8.6 ms (3.4x-6.6x faster) with
    # <= 1 ULP BF16 delta (max_err = 3.05e-5).
    if _active.get() and not is_kda and k == 128 and v == 128:
        bv = 16 if (n is not None and n <= 16) else 32
        return bv, 4
    bv, nw = orig_fn(
        n, h, hv, k, v, is_kda, target_verify=target_verify, cache_steps=cache_steps
    )
    return bv, nw


def _autotuner(kernel):
    while not hasattr(kernel, "configs"):
        kernel = kernel.fn
    return kernel


def _kernel_launcher(original, config, eligible):
    """Clone one Triton autotuner with a fixed config without mutating it."""
    original_auto = _autotuner(original)
    pinned_auto = copy.copy(original_auto)
    pinned_auto.configs = [config]
    pinned_auto.cache = {}
    if original is original_auto:
        pinned = pinned_auto
    else:
        pinned = copy.copy(original)
        pinned.fn = pinned_auto

    class PinnedKernel:
        @classmethod
        def __class_getitem__(cls, grid):
            def launch(*args, **kwargs):
                if _active.get() and eligible(kwargs):
                    return pinned[grid](*args, **kwargs)
                return original[grid](*args, **kwargs)

            return launch

    return PinnedKernel


def _gdn_kkt_eligible(kwargs):
    k = kwargs.get("k")
    return (
        getattr(k, "dtype", None) is torch.bfloat16
        and kwargs.get("H") == 24
        and kwargs.get("Hg") == 8
        and kwargs.get("K") == 128
        and kwargs.get("BT") == 64
        and kwargs.get("BC") == 16
    )


def _gdn_chunk_h_eligible(kwargs):
    k = kwargs.get("k")
    v = kwargs.get("v")
    return (
        getattr(k, "dtype", None) is torch.bfloat16
        and getattr(v, "dtype", None) is torch.bfloat16
        and kwargs.get("H") == 24
        and kwargs.get("Hg") == 8
        and kwargs.get("K") == 128
        and kwargs.get("V") == 128
        and kwargs.get("BT") == 64
        and not kwargs.get("USE_GK", False)
    )


def _gdn_pinned_kernel_hooks():
    """Keep S5000 GDN launch choices independent of autotuner warmup size."""
    import triton
    from sglang.kernels.ops.attention.fla import chunk_delta_h, chunk_fwd

    kkt_target = (
        "sglang.kernels.ops.attention.fla.chunk_fwd."
        "chunk_gated_delta_rule_fwd_kkt_solve_kernel"
    )
    h_target = (
        "sglang.kernels.ops.attention.fla.chunk_delta_h."
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"
    )
    kkt = chunk_fwd.chunk_gated_delta_rule_fwd_kkt_solve_kernel
    h = chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64
    return [
        (
            kkt_target,
            _kernel_launcher(
                kkt,
                triton.Config({"BK": 32}, num_warps=1, num_stages=3),
                _gdn_kkt_eligible,
            ),
        ),
        (
            h_target,
            _kernel_launcher(
                h,
                triton.Config({"BV": 64}, num_warps=8, num_stages=2),
                _gdn_chunk_h_eligible,
            ),
        ),
    ]


def _get_top_logprobs_raw_musa(
    original,
    logprobs,
    top_logprobs_nums,
    stage,
    extend_logprob_pruned_lens_cpu=None,
    no_copy_to_cpu=False,
):
    if (
        not _active.get()
        or logprobs.device.type != "musa"
        or not top_logprobs_nums
        or logprobs.numel() == 0
    ):
        return original(
            logprobs,
            top_logprobs_nums,
            stage,
            extend_logprob_pruned_lens_cpu=extend_logprob_pruned_lens_cpu,
            no_copy_to_cpu=no_copy_to_cpu,
        )
    max_k = max(top_logprobs_nums)
    if max_k != 1:
        return original(
            logprobs,
            top_logprobs_nums,
            stage,
            extend_logprob_pruned_lens_cpu=extend_logprob_pruned_lens_cpu,
            no_copy_to_cpu=no_copy_to_cpu,
        )
    from sglang.srt.layers.logprob_processor import LogprobStage

    indices = torch.argmax(logprobs, dim=-1, keepdim=True)
    values = logprobs.gather(-1, indices)
    if not no_copy_to_cpu:
        values = values.tolist()
        indices = indices.tolist()

    top_logprobs_val = []
    top_logprobs_idx = []
    if stage == LogprobStage.DECODE:
        for i, k in enumerate(top_logprobs_nums):
            top_logprobs_val.append(values[i][:k])
            top_logprobs_idx.append(indices[i][:k])
    else:
        pt = 0
        for k, pruned_len in zip(top_logprobs_nums, extend_logprob_pruned_lens_cpu):
            if pruned_len <= 0:
                top_logprobs_val.append([])
                top_logprobs_idx.append([])
                continue
            top_logprobs_val.append([values[pt + j][:k] for j in range(pruned_len)])
            top_logprobs_idx.append([indices[pt + j][:k] for j in range(pruned_len)])
            pt += pruned_len
    return top_logprobs_val, top_logprobs_idx


def _moe_sum_reduce_musa(original, input, output, routed_scaling_factor):
    if (
        _active.get()
        and input.device.type == "musa"
        and input.ndim == 3
        and input.shape[0] >= 1024
        and input.stride(2) == 1
        and output.stride(1) == 1
    ):
        resolve_op("moe_sum_reduce")(input, routed_scaling_factor, output=output)
        return
    return original(input, output, routed_scaling_factor)


def _try_get_optimal_moe_config_musa(
    original,
    w1_shape,
    w2_shape,
    top_k,
    dtype,
    M,
    is_marlin=False,
    block_shape=None,
    per_channel_quant=False,
    return_down_config=False,
):
    if (
        _active.get()
        and dtype is None
        and not is_marlin
        and block_shape is None
        and not per_channel_quant
        and len(w2_shape) == 3
        and w2_shape[0] == 512
        and w2_shape[2] == 80
        and hasattr(torch, "musa")
        and torch.musa.is_available()
    ):
        if M <= 512:
            cfg = {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 1,
            }
        elif M < 4096:
            cfg = {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "num_warps": 4,
                "num_stages": 1,
            }
        else:
            cfg = {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
                "num_warps": 8,
                "num_stages": 1,
            }
        if return_down_config:
            return cfg, (None, None)
        return cfg
    return original(
        w1_shape,
        w2_shape,
        top_k,
        dtype,
        M,
        is_marlin=is_marlin,
        block_shape=block_shape,
        per_channel_quant=per_channel_quant,
        return_down_config=return_down_config,
    )


def _fused_experts_impl_chunked_musa(
    original, hidden_states, w1, w2, topk_weights, topk_ids, *args, **kwargs
):
    limit = 65536
    rows = hidden_states.shape[0]
    inputs = (hidden_states, w1, w2, topk_weights, topk_ids)
    if (
        not _active.get()
        or rows <= limit
        or hidden_states.device.type != "musa"
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or topk_weights.shape[0] != rows
        or topk_ids.shape != topk_weights.shape
    ):
        return original(*inputs, *args, **kwargs)
    bound = signature(original).bind(*inputs, *args, **kwargs)
    bound.apply_defaults()
    options = bound.arguments
    if any(
        options.get(key)
        for key in (
            "no_combine",
            "defer_sum",
            "per_channel_quant",
            "use_fp8_w8a8",
            "use_int8_w8a8",
            "use_int8_w8a16",
            "use_int4_w4a16",
            "no_combine_keep_router_weight",
        )
    ) or any(
        options.get(key) is not None
        for key in (
            "a1_q",
            "a1_scale",
            "a2_scale",
            "w1_scale",
            "w2_scale",
            "w1_zp",
            "w2_zp",
            "block_shape",
            "hooks",
        )
    ):
        return original(*inputs, *args, **kwargs)
    inplace = options.get("inplace", False)
    output = hidden_states if inplace else torch.empty_like(hidden_states)
    for start in range(0, rows, limit):
        part = slice(start, start + limit)
        chunk = original(
            hidden_states[part],
            w1,
            w2,
            topk_weights[part],
            topk_ids[part],
            *args,
            **kwargs,
        )
        if not inplace:
            output[part].copy_(chunk)
    return output


def hooks():
    from importlib.util import find_spec

    from sglang.srt.plugins.hook_registry import HookType

    models = ["sglang.srt.models.qwen4_exp.Qwen4ExpForConditionalGeneration"]
    if find_spec("sglang.srt.models.qwen4_exp_mtp") is not None:
        models.append("sglang.srt.models.qwen4_exp_mtp.Qwen4ExpForCausalLMMTP")
    return [
        (
            "sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend.forward_extend",
            _extend_gdn,
            HookType.AROUND,
        ),
        *((name + ".forward", _forward, HookType.AROUND) for name in models),
        (
            "sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent._select_recurrent_launch_config",
            _select_recurrent_launch_config_musa,
            HookType.AROUND,
        ),
        *(
            (target, hook, HookType.REPLACE)
            for target, hook in _gdn_pinned_kernel_hooks()
        ),
        (
            "sglang.srt.layers.logprob_processor.get_top_logprobs_raw",
            _get_top_logprobs_raw_musa,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe.moe_sum_reduce",
            _moe_sum_reduce_musa,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe.try_get_optimal_moe_config",
            _try_get_optimal_moe_config_musa,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config.try_get_optimal_moe_config",
            _try_get_optimal_moe_config_musa,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe.fused_experts_impl",
            _fused_experts_impl_chunked_musa,
            HookType.AROUND,
        ),
    ]
