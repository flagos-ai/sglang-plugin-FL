# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MUSA launch policies scoped to Qwen3.8 target and draft forwards."""

import copy
from contextvars import ContextVar
from inspect import signature

import torch

from sglang_fl.dispatch import resolve_op

_active = ContextVar("qwen38_musa_forward", default=False)
_current_forward_batch = ContextVar("qwen38_musa_forward_batch", default=None)


def _extract_forward_batch(args, kwargs):
    fb = kwargs.get("forward_batch")
    if fb is not None:
        return fb
    for arg in args:
        if hasattr(arg, "global_num_tokens_cpu") and hasattr(arg, "forward_mode"):
            return arg
    return None


def _forward(original, model, *args, **kwargs):
    is_qwen38 = getattr(model, "_fl_qwen38", False)
    token = _active.set(is_qwen38)
    fb_token = _current_forward_batch.set(
        _extract_forward_batch(args, kwargs) if is_qwen38 else None
    )
    try:
        return original(model, *args, **kwargs)
    finally:
        _current_forward_batch.reset(fb_token)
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


def _gdn_kkt_launcher(original, fallback_config):
    """Route eligible Qwen3.8 GDN KKT solves to FlagOS GQA-reused Neumann."""
    pinned_fallback = _kernel_launcher(original, fallback_config, _gdn_kkt_eligible)

    class KktSolveLauncher:
        @classmethod
        def __class_getitem__(cls, grid):
            def launch(*args, **kwargs):
                if (
                    _active.get()
                    and not args
                    and _gdn_kkt_eligible(kwargs)
                    and kwargs.get("cu_seqlens") is not None
                    and kwargs.get("chunk_indices") is not None
                ):
                    k = kwargs["k"]
                    g = kwargs["g"]
                    beta = kwargs["beta"]
                    a_out = kwargs["A"]
                    if (
                        k.device.type == "musa"
                        and k.is_contiguous()
                        and g.is_contiguous()
                        and beta.is_contiguous()
                        and a_out.is_contiguous()
                    ):
                        op = resolve_op("qwen4_gdn_kkt_solve")
                        return op(
                            k,
                            g,
                            beta,
                            a_out,
                            kwargs["cu_seqlens"],
                            kwargs["chunk_indices"],
                            int(kwargs["T"]),
                            int(kwargs["H"]),
                            int(kwargs["Hg"]),
                            int(kwargs["K"]),
                            BT=int(kwargs["BT"]),
                        )
                return pinned_fallback[grid](*args, **kwargs)

            return launch

    return KktSolveLauncher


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
            _gdn_kkt_launcher(
                kkt,
                triton.Config({"BK": 32}, num_warps=1, num_stages=3),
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


_MATE_GROUPED_GEMM = None
_MATE_GROUPED_GEMM_PROBED = False
_MATE_RAGGED_MOE_GEMM = None
_MATE_RAGGED_MOE_GEMM_PROBED = False
_MATE_GDN_DECODE = None
_MATE_GDN_DECODE_PROBED = False


def _get_mate_grouped_gemm():
    global _MATE_GROUPED_GEMM, _MATE_GROUPED_GEMM_PROBED
    if not _MATE_GROUPED_GEMM_PROBED:
        _MATE_GROUPED_GEMM_PROBED = True
        try:
            import mate

            fn = getattr(
                getattr(mate, "deep_gemm", None),
                "m_grouped_bf16_gemm_nt_contiguous",
                None,
            )
            if callable(fn):
                _MATE_GROUPED_GEMM = fn
        except Exception:
            _MATE_GROUPED_GEMM = None
    return _MATE_GROUPED_GEMM


def _get_mate_ragged_moe_gemm():
    global _MATE_RAGGED_MOE_GEMM, _MATE_RAGGED_MOE_GEMM_PROBED
    if not _MATE_RAGGED_MOE_GEMM_PROBED:
        _MATE_RAGGED_MOE_GEMM_PROBED = True
        try:
            import mate

            fn = getattr(
                getattr(mate, "gemm", None),
                "ragged_m_moe_gemm_16bit",
                None,
            )
            if callable(fn):
                _MATE_RAGGED_MOE_GEMM = fn
        except Exception:
            _MATE_RAGGED_MOE_GEMM = None
    return _MATE_RAGGED_MOE_GEMM


def _get_mate_gdn_decode():
    global _MATE_GDN_DECODE, _MATE_GDN_DECODE_PROBED
    if not _MATE_GDN_DECODE_PROBED:
        _MATE_GDN_DECODE_PROBED = True
        try:
            import mate

            fn = getattr(mate, "gated_delta_rule_decode", None)
            if callable(fn):
                _MATE_GDN_DECODE = fn
        except Exception:
            _MATE_GDN_DECODE = None
    return _MATE_GDN_DECODE


def _gdn_target_verify_musa(
    original,
    self,
    A_log,
    dt_bias,
    q,
    k,
    v,
    a,
    b,
    *,
    ssm_states,
    cache_indices,
    query_start_loc,
    intermediate_states_buffer,
    intermediate_state_indices,
    cache_steps,
    retrieve_parent_token,
    **kwargs,
):
    mate_decode = _get_mate_gdn_decode()
    if (
        _active.get()
        and mate_decode is not None
        and retrieve_parent_token is None
        and not kwargs.get("stable_rows", False)
        and not kwargs.get("is_kda", False)
        and not kwargs.get("cache_ring", False)
        and kwargs.get("lower_bound") is None
        and A_log is not None
        and dt_bias is not None
        and a is not None
        and b is not None
        and ssm_states is not None
        and cache_indices is not None
        and query_start_loc is not None
        and intermediate_states_buffer is not None
        and q.device.type == "musa"
        and q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and q.shape[0] == 1
        and k.shape[0] == 1
        and v.shape[0] == 1
        and q.dtype is torch.bfloat16
        and k.dtype is torch.bfloat16
        and v.dtype is torch.bfloat16
        and q.shape[3] == 128
        and v.shape[3] == 128
        and ssm_states.dtype is torch.float32
        and ssm_states.is_contiguous()
        and A_log.dtype is torch.float32
        and dt_bias.dtype in (torch.float32, torch.bfloat16)
        and cache_indices.dtype in (torch.int32, torch.int64)
        and intermediate_states_buffer.dtype is torch.float32
        and intermediate_states_buffer.is_contiguous()
        and cache_steps is not None
        and cache_steps > 1
    ):
        seq_len = q.shape[1]
        batch_size = query_start_loc.shape[0] - 1
        num_heads = q.shape[2]
        num_v_heads = v.shape[2]
        if (
            batch_size > 0
            and seq_len == batch_size * cache_steps
            and cache_indices.ndim == 1
            and cache_indices.shape[0] == batch_size
            and ssm_states.ndim == 4
            and ssm_states.shape[1:] == (num_v_heads, 128, 128)
            and intermediate_states_buffer.ndim == 5
            and intermediate_states_buffer.shape[0] >= batch_size
            and intermediate_states_buffer.shape[1] >= cache_steps
            and intermediate_states_buffer.shape[2:] == (num_v_heads, 128, 128)
        ):
            q4 = q.reshape(batch_size, cache_steps, num_heads, 128)
            k4 = k.reshape(batch_size, cache_steps, num_heads, 128)
            v4 = v.reshape(batch_size, cache_steps, num_v_heads, 128)
            a3 = a.reshape(batch_size, cache_steps, num_v_heads)
            b3 = b.reshape(batch_size, cache_steps, num_v_heads)
            if q4.stride(-1) != 1 or q4.stride(-2) != 128:
                q4 = q4.contiguous()
            if k4.stride(-1) != 1 or k4.stride(-2) != 128:
                k4 = k4.contiguous()
            if v4.stride(-1) != 1 or v4.stride(-2) != 128:
                v4 = v4.contiguous()
            if a3.stride(-1) != 1:
                a3 = a3.contiguous()
            if b3.stride(-1) != 1:
                b3 = b3.contiguous()
            out, _ = mate_decode(
                q=q4,
                k=k4,
                v=v4,
                state=ssm_states,
                A_log=A_log,
                a=a3,
                dt_bias=dt_bias,
                b=b3,
                state_layout="VK",
                state_indices=cache_indices,
                scale=None,
                output=None,
                intermediate_states_buffer=intermediate_states_buffer,
                disable_state_update=True,
                use_qk_l2norm=True,
            )
            return out.view(1, seq_len, num_v_heads, 128)
    return original(
        self,
        A_log,
        dt_bias,
        q,
        k,
        v,
        a,
        b,
        ssm_states=ssm_states,
        cache_indices=cache_indices,
        query_start_loc=query_start_loc,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        cache_steps=cache_steps,
        retrieve_parent_token=retrieve_parent_token,
        **kwargs,
    )


def _can_use_hybrid_prefill_moe(hidden_states, w1, w2, topk_weights, topk_ids, options):
    if (
        not isinstance(w1, torch.Tensor)
        or not isinstance(w2, torch.Tensor)
        or hidden_states.dtype is not torch.bfloat16
        or w1.dtype is not torch.bfloat16
        or w2.dtype is not torch.bfloat16
        or hidden_states.ndim != 2
        or hidden_states.shape[0] < 4096
        or hidden_states.shape[1] != 2560
        or hidden_states.stride(1) != 1
        or tuple(w1.shape) != (512, 160, 2560)
        or tuple(w2.shape) != (512, 2560, 80)
        or topk_ids.ndim != 2
        or topk_ids.shape[1] != 10
        or not w2.is_contiguous()
        or not hasattr(torch, "musa")
        or not torch.musa.is_available()
        or torch.musa.is_current_stream_capturing()
    ):
        return False
    if options.get("activation", "silu") != "silu":
        return False
    if options.get("apply_router_weight_on_input", False):
        return False
    if options.get("routed_scaling_factor") not in (None, 1.0):
        return False
    if any(
        options.get(key) is not None
        for key in ("b1", "b2", "expert_map", "down_config")
    ):
        return False
    if options.get("num_fused_shared_experts", 0) != 0:
        return False
    return (
        _get_mate_ragged_moe_gemm() is not None or _get_mate_grouped_gemm() is not None
    )


def _run_hybrid_prefill_moe_chunk(
    x_chunk, w1, w2, topk_w_chunk, topk_ids_chunk, out_chunk
):
    unperm_sum = resolve_op("qwen4_moe_unperm_sum")
    ragged_gemm = _get_mate_ragged_moe_gemm()
    if ragged_gemm is not None:
        g1_packed = resolve_op("qwen4_moe_prefill_g1_silu_packed")
        d1_act, inv_perm, expert_counts = g1_packed(
            x_chunk, w1, topk_ids_chunk, block_m=64
        )
        d2_sorted = torch.empty(
            (d1_act.shape[0], w2.shape[1]),
            dtype=torch.bfloat16,
            device=x_chunk.device,
        )
        ragged_gemm(d1_act, w2, expert_counts, d2_sorted, gemm_mode="per_expert")
        del d1_act, expert_counts
        unperm_sum(d2_sorted, inv_perm, topk_w_chunk, out=out_chunk)
        del d2_sorted, inv_perm
        return

    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        moe_align_block_size,
    )

    mate_gemm = _get_mate_grouped_gemm()
    g1_silu = resolve_op("qwen4_moe_prefill_g1_silu")
    sorted_ids, expert_ids, ntp = moe_align_block_size(topk_ids_chunk, 128, 512)
    d1_act, inv_perm, m_indices = g1_silu(
        x_chunk, w1, sorted_ids, expert_ids, ntp, topk_ids_chunk.shape[1], align_m=128
    )
    del sorted_ids, expert_ids, ntp
    d2_sorted = torch.empty(
        (d1_act.shape[0], w2.shape[1]), dtype=torch.bfloat16, device=x_chunk.device
    )
    mate_gemm(d1_act, w2, d2_sorted, m_indices, alignment_m=128)
    del d1_act, m_indices
    unperm_sum(d2_sorted, inv_perm, topk_w_chunk, out=out_chunk)
    del d2_sorted, inv_perm


def _can_use_fused_decode_moe(hidden_states, w1, w2, topk_weights, topk_ids, options):
    if (
        not isinstance(w1, torch.Tensor)
        or not isinstance(w2, torch.Tensor)
        or hidden_states.dtype is not torch.bfloat16
        or w1.dtype is not torch.bfloat16
        or w2.dtype is not torch.bfloat16
        or hidden_states.ndim != 2
        or hidden_states.shape[0] == 0
        or hidden_states.shape[0] > 512
        or hidden_states.shape[1] != 2560
        or hidden_states.stride(1) != 1
        or tuple(w1.shape) != (512, 160, 2560)
        or tuple(w2.shape) != (512, 2560, 80)
        or topk_ids.ndim != 2
        or topk_ids.shape[1] != 10
        or not hasattr(torch, "musa")
        or not torch.musa.is_available()
    ):
        return False
    if options.get("activation", "silu") != "silu":
        return False
    if options.get("apply_router_weight_on_input", False):
        return False
    if options.get("routed_scaling_factor") not in (None, 1.0):
        return False
    if any(
        options.get(key) is not None
        for key in ("b1", "b2", "expert_map", "down_config")
    ):
        return False
    if options.get("num_fused_shared_experts", 0) != 0:
        return False
    return True


def _run_fused_decode_moe(hidden_states, w1, w2, topk_weights, topk_ids, inplace):
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        moe_align_block_size,
    )

    g1_silu = resolve_op("qwen4_moe_decode_g1_silu")
    g2 = resolve_op("qwen4_moe_decode_g2")
    sum_reduce = resolve_op("moe_sum_reduce")
    rows, hidden = hidden_states.shape
    top_k = topk_ids.shape[1]
    sorted_ids, expert_ids, ntp = moe_align_block_size(topk_ids, 16, 512)
    c1_act = g1_silu(hidden_states, w1, sorted_ids, expert_ids, ntp, top_k)
    c2_flat = g2(c1_act, w2, topk_weights, sorted_ids, expert_ids, ntp)
    output = hidden_states if inplace else torch.empty_like(hidden_states)
    sum_reduce(c2_flat.view(rows, top_k, hidden), 1.0, output=output)
    return output


def _fused_experts_impl_chunked_musa(
    original, hidden_states, w1, w2, topk_weights, topk_ids, *args, **kwargs
):
    limit = 32768
    rows = hidden_states.shape[0]
    inputs = (hidden_states, w1, w2, topk_weights, topk_ids)
    if (
        not _active.get()
        or (rows > 512 and rows < 8192)
        or rows == 0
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
    if rows <= 512:
        if _can_use_fused_decode_moe(
            hidden_states, w1, w2, topk_weights, topk_ids, options
        ):
            return _run_fused_decode_moe(
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                bool(options.get("inplace", False)),
            )
        return original(*inputs, *args, **kwargs)
    use_hybrid = _can_use_hybrid_prefill_moe(
        hidden_states, w1, w2, topk_weights, topk_ids, options
    )
    if not use_hybrid and rows <= limit:
        return original(*inputs, *args, **kwargs)
    inplace = options.get("inplace", False)
    output = hidden_states if inplace else torch.empty_like(hidden_states)
    for start in range(0, rows, limit):
        part = slice(start, start + limit)
        if use_hybrid:
            _run_hybrid_prefill_moe_chunk(
                hidden_states[part],
                w1,
                w2,
                topk_weights[part],
                topk_ids[part],
                output[part],
            )
        else:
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


def _copy_result_to_cpu_musa(original, self, batch_result, batch):
    if (
        not getattr(self, "enable_async_d2h_copy", False)
        and hasattr(torch, "musa")
        and torch.musa.is_available()
    ):
        batch_result.copy_to_cpu(
            return_logprob=batch.return_logprob,
            return_hidden_states=batch.return_hidden_states,
        )
        return
    return original(self, batch_result, batch)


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
        (
            "sglang.srt.layers.attention.linear.kernels.gdn_triton.TritonGDNKernel.target_verify",
            _gdn_target_verify_musa,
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
        (
            "sglang.srt.managers.scheduler.Scheduler._copy_result_to_cpu",
            _copy_result_to_cpu_musa,
            HookType.AROUND,
        ),
    ]
