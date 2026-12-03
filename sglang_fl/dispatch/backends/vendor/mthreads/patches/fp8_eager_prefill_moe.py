# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextvars import ContextVar
from functools import lru_cache, partial
from importlib import import_module
from inspect import signature

from .prefill_graph import prefill_capture_runner

_runner = ContextVar("sglang_fl_musa_eager_prefill_moe", default=None)


def _is_glm_prefill(model_runner, disaggregation_mode):
    return (
        disaggregation_mode in ("prefill", "null")
        and not model_runner.is_draft_worker
        and "Glm5NextForConditionalGeneration"
        in (model_runner.model_config.hf_config.architectures or ())
    )


def _is_glm_eager_prefill(model_runner, disaggregation_mode):
    if model_runner.is_draft_worker:
        # NextN shares the FP8 expert layout with the target. Only the
        # prompt's eager extend uses this path; speculative replay keeps its
        # existing kernels and capture semantics.
        return (
            disaggregation_mode == "null"
            and "Glm5NextForConditionalGenerationNextN"
            in (model_runner.model_config.hf_config.architectures or ())
        )
    return _is_glm_prefill(model_runner, disaggregation_mode)


def _scope_eager_prefill(original, eager_runner, forward_batch, *args, **kwargs):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.runtime_context import get_disagg

    runner = eager_runner.model_runner
    eligible = (
        # MIXED also reaches the target eager extend runner on MUSA. The
        # routed experts operate independently on prefill and decode rows.
        forward_batch.forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        and forward_batch.input_ids is not None
        and forward_batch.input_ids.numel() > 0
        and _is_glm_eager_prefill(runner, get_disagg().disaggregation_mode)
    )
    if not eligible and _runner.get() is None:
        return original(eager_runner, forward_batch, *args, **kwargs)
    token = _runner.set(runner if eligible else None)
    try:
        return original(eager_runner, forward_batch, *args, **kwargs)
    finally:
        _runner.reset(token)


def _can_use_packed(call):
    import torch

    a = call["hidden_states"]
    ids, weights = call["topk_ids"], call["topk_weights"]
    if (
        a.device.type != "musa"
        or a.ndim != 2
        or a.shape[0] == 0
        or a.shape[1] != 4096
        or a.dtype != torch.bfloat16
        or not a.is_contiguous()
        or call["block_shape"] != [128, 128]
        or call["activation"] != "silu"
        or call["swiglu_limit"] != 10
        or not all(call[key] for key in ("is_gated", "use_fp8_w8a8", "filter_expert"))
        or call["routed_scaling_factor"] not in (None, 1.0, 2.5)
        or any(
            call[key] is not None
            for key in (
                "b1",
                "b2",
                "w1_zp",
                "w2_zp",
                "a2_scale",
                "gemm1_alpha",
                "gemm1_limit",
                "hooks",
            )
        )
        or any(
            call[key]
            for key in (
                "no_combine",
                "defer_sum",
                "apply_router_weight_on_input",
                "down_moe_use_tma",
                "up_moe_use_tma",
                "fuse_swiglu_interleaved",
                "use_int8_w8a8",
                "use_int8_w8a16",
                "use_int4_w4a16",
                "per_channel_quant",
                "no_combine_keep_router_weight",
            )
        )
    ):
        return False
    rows = a.shape[0]
    tensors = (
        (ids, (rows, 8), torch.int32),
        (weights, (rows, 8), torch.float32),
        (call["w1"], (36, 4096, 4096), torch.float8_e4m3fn),
        (call["w2"], (36, 4096, 2048), torch.float8_e4m3fn),
        (call["w1_scale"], (36, 32, 32), torch.float32),
        (call["w2_scale"], (36, 32, 16), torch.float32),
    )
    if not all(
        value is not None
        and value.shape == shape
        and value.dtype == dtype
        and value.device == a.device
        and value.is_contiguous()
        for value, shape, dtype in tensors
    ):
        return False
    quantized, scales = call["a1_q"], call["a1_scale"]
    if quantized is None:
        return scales is None
    return (
        scales is not None
        and quantized.shape == (rows, 4096)
        and scales.shape == (rows, 32)
        and scales.dtype == torch.float32
        and quantized.dtype == torch.float8_e4m3fn
        and quantized.is_contiguous()
        and quantized.device == scales.device == a.device
    )


def _launch_into_output(operator, *args, **kwargs):
    operator(*args, **kwargs)


@lru_cache(maxsize=1)
def _packed_moe_graph_break():
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        eager_on_graph,
    )

    return eager_on_graph(_launch_into_output)


def _route_eager_prefill_moe(layer, arguments, original, *args, **kwargs):
    runner = _runner.get()
    graph_runner = prefill_capture_runner.get()
    if runner is None and graph_runner is None:
        return original(*args, **kwargs)

    import torch
    from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel

    from sglang_fl.dispatch import get_default_manager

    if graph_runner is not None:
        from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
            BreakableCudaGraphBackend,
        )

        if not isinstance(
            graph_runner.backend, BreakableCudaGraphBackend
        ) or not _is_glm_prefill(
            graph_runner.model_runner,
            get_disagg().disaggregation_mode,
        ):
            return original(*args, **kwargs)
    capturing = torch.musa.is_current_stream_capturing()
    bound = arguments.bind(*args, **kwargs)
    bound.apply_defaults()
    call = bound.arguments
    if (
        get_exec().moe.enable_fused_moe_sum_all_reduce
        or not _can_use_packed(call)
        or (capturing and graph_runner is None)
    ):
        return original(*args, **kwargs)

    manager = get_default_manager()
    try:
        factory = manager.resolve_candidates("make_fp8_eager_prefill_moe_workspace")[0]
        operator = manager.resolve_candidates("fp8_eager_prefill_moe")[0]
    except RuntimeError:
        return original(*args, **kwargs)
    if factory.impl_id != operator.impl_id:
        return original(*args, **kwargs)

    a = call["hidden_states"]
    rows = a.shape[0]
    if graph_runner is not None:
        workspaces = getattr(graph_runner, "_fl_fp8_graph_megamoe_workspaces", None)
        if workspaces is None:
            workspaces = graph_runner._fl_fp8_graph_megamoe_workspaces = {}
        key = a.device, rows, factory.impl_id
        workspace = workspaces.get(key)
        if workspace is None and not capturing:
            workspace = factory.fn(a.device, rows)
            if workspace is not None:
                workspaces[key] = workspace
        if workspace is None:
            return original(*args, **kwargs)
    else:
        stream = torch.musa.current_stream(a.device).musa_stream
        workspaces = getattr(runner, "_fl_fp8_eager_moe_workspaces", None)
        if workspaces is None:
            workspaces = runner._fl_fp8_eager_moe_workspaces = {}
        key = a.device, stream, factory.impl_id
        capacity, workspace = workspaces.get(key, (0, None))
        if rows > capacity:
            config = runner.server_args
            # Draft tail routing may only use one row per request.
            planned_rows = (
                config.max_running_requests
                if runner.is_draft_worker
                else config.chunked_prefill_size
            )
            capacity = max(rows, planned_rows or 0)
            workspace = factory.fn(a.device, capacity)
            if workspace is None and capacity > rows:
                # An oversized chunk hint must not reject a smaller forward.
                capacity = rows
                workspace = factory.fn(a.device, capacity)
            if workspace is None:
                return original(*args, **kwargs)
            workspaces[key] = capacity, workspace

    activation, scale = call["a1_q"], call["a1_scale"]
    if activation is None:
        from sglang.kernels.ops.moe import fused_moe_triton_kernels as kernels

        quantize = (
            kernels.sglang_per_token_group_quant_fp8
            if kernels._is_cuda
            else kernels.per_token_group_quant_fp8
        )
        activation, scale = quantize(a, 128)
    if call["inplace"]:
        out = a
    else:
        with layer.use_symmetric_memory(
            get_parallel().tp_group, disabled=not layer.is_allocation_symmetric()
        ):
            out = torch.empty_like(a)

    routed_scaling_factor = call["routed_scaling_factor"]
    tensors = (
        activation,
        call["w1"],
        call["w2"],
        scale,
        call["w1_scale"],
        call["w2_scale"],
        call["topk_ids"],
        call["topk_weights"],
        out,
    )
    factor = 1.0 if routed_scaling_factor is None else routed_scaling_factor
    if graph_runner is not None:
        # Keep the verified active-length DeepGEMM contract in a native BCG
        # eager segment. The surrounding graph consumes the prebound output.
        _packed_moe_graph_break()(
            operator.fn,
            *tensors,
            routed_scaling_factor=factor,
            workspace=workspace,
        )
        return out
    return operator.fn(*tensors, routed_scaling_factor=factor, workspace=workspace)


_MUSA_FP8_EXPERTS_TILE_ROWS = 16_384


def _tile_inplace_fp8_experts(arguments, original, *args, **kwargs):
    if _runner.get() is None and prefill_capture_runner.get() is None:
        return original(*args, **kwargs)
    hidden_states = args[0] if args else kwargs["hidden_states"]
    rows = hidden_states.shape[0]
    if rows <= _MUSA_FP8_EXPERTS_TILE_ROWS or hidden_states.device.type != "musa":
        return original(*args, **kwargs)

    bound = arguments.bind(*args, **kwargs)
    bound.apply_defaults()
    call = bound.arguments
    if (
        not call["use_fp8_w8a8"]
        or not call["inplace"]
        or call["no_combine"]
        or call["defer_sum"]
    ):
        return original(*args, **kwargs)

    from sglang.srt.runtime_context import get_exec

    if get_exec().moe.enable_fused_moe_sum_all_reduce:
        return original(*args, **kwargs)

    # Activation quantization can be deferred or supplied as rowwise FP8 data.
    row_tensors = ["hidden_states", "topk_weights", "topk_ids"]
    prequantized = call["a1_q"] is not None
    if prequantized:
        scales = call["a1_scale"]
        if scales is None or not scales.ndim or scales.shape[0] < rows:
            return original(*args, **kwargs)
    elif call["a1_scale"] is not None and call["a1_scale"].numel() != 1:
        # A scale without prequantized activations belongs to the input as a whole.
        return original(*args, **kwargs)
    if call["a2_scale"] is not None and call["a2_scale"].numel() != 1:
        return original(*args, **kwargs)

    # DP attention can gather multiple prefill chunks before this call.
    # Route packing and the in-place expert sum are independent across rows.
    tile = dict(call)
    for start in range(0, rows, _MUSA_FP8_EXPERTS_TILE_ROWS):
        active = slice(start, start + _MUSA_FP8_EXPERTS_TILE_ROWS)
        for name in row_tensors:
            tile[name] = call[name][active]
        if prequantized:
            quantized_rows = slice(start, (min(active.stop, rows) + 3) // 4 * 4)
            tile["a1_q"] = call["a1_q"][quantized_rows]
            tile["a1_scale"] = call["a1_scale"][quantized_rows]
        original(**tile)
    return hidden_states


def setup_fp8_eager_prefill_moe() -> None:
    from sglang.srt.model_executor.runner.eager_runner import EagerRunner
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    name = "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe"
    layer = import_module(name)
    sequence = getattr(layer, "_fused_moe_kernel_sequence", None)
    forward = getattr(EagerRunner, "execute", None)
    if sequence is None or forward is None:
        return
    arguments = signature(sequence)
    if "no_combine_keep_router_weight" not in arguments.parameters:
        return
    if tuple(signature(forward).parameters)[:2] != ("self", "forward_batch"):
        return

    HookRegistry.register(
        "sglang.srt.model_executor.runner.eager_runner.EagerRunner.execute",
        _scope_eager_prefill,
        HookType.AROUND,
    )
    HookRegistry.register(
        name + "._fused_moe_kernel_sequence",
        partial(_route_eager_prefill_moe, layer, arguments),
        HookType.AROUND,
    )

    experts = getattr(layer, "fused_experts_impl", None)
    if experts is not None:
        expert_arguments = signature(experts)
        if {"a1_q", "a2_scale", "defer_sum"} <= expert_arguments.parameters.keys():
            HookRegistry.register(
                name + ".fused_experts_impl",
                partial(_tile_inplace_fp8_experts, expert_arguments),
                HookType.AROUND,
            )
