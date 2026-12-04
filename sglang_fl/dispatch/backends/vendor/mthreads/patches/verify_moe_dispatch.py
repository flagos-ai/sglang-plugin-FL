# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Route eligible GLM target-verify FP8 expert projections to the MP31 provider."""

from contextvars import ContextVar
from functools import partial
from importlib import import_module
from inspect import signature

_capture = ContextVar("sglang_fl_musa_fp8_verify_capture", default=None)
_sequence = ContextVar("sglang_fl_musa_fp8_verify_sequence", default=None)
_model = "Glm5NextForConditionalGeneration"
_sequence_module = "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe"
_capture_target = (
    "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend"
    ".FullCudaGraphBackend.capture_one"
)


def _capture_verify(original, backend, shape_key, *args, **kwargs):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    runner = backend._cuda_graph_runner
    mode = getattr(runner, "capture_forward_mode", None)
    if mode != ForwardMode.TARGET_VERIFY:
        return original(backend, shape_key, *args, **kwargs)
    model = runner.model_runner
    if (
        str(model.device).partition(":")[0] != "musa"
        or model.is_draft_worker
        or _model not in (model.model_config.hf_config.architectures or ())
    ):
        return original(backend, shape_key, *args, **kwargs)

    token = _capture.set(True)
    try:
        return original(backend, shape_key, *args, **kwargs)
    finally:
        _capture.reset(token)


def _scope_sequence(arguments, original, *args, **kwargs):
    if not _capture.get():
        return original(*args, **kwargs)

    call = arguments.bind(*args, **kwargs)
    call.apply_defaults()
    values = call.arguments
    if (
        values["activation"] != "silu"
        or values["swiglu_limit"] != 10
        or not (
            values["filter_expert"] and values["is_gated"] and values["use_fp8_w8a8"]
        )
        or any(
            values[key]
            for key in (
                "hooks",
                "down_moe_use_tma",
                "up_moe_use_tma",
                "fuse_swiglu_interleaved",
                "apply_router_weight_on_input",
                "no_combine",
                "defer_sum",
            )
        )
    ):
        return original(*args, **kwargs)

    scope = {"ids": values["topk_ids"], "routing": None}
    token = _sequence.set(scope)
    try:
        return original(*args, **kwargs)
    finally:
        _sequence.reset(token)


def _compatible(call, scope, down):
    import torch

    config = call["config"]
    a, b, c = (call[key] for key in ("A", "B", "C"))
    indices, weights = call["topk_ids"], call["topk_weights"]
    local_routes = indices.numel()
    n, k = b.shape[1:]
    fp8 = torch.float8_e4m3fn
    return (
        indices is scope["ids"]
        and indices.dtype == torch.int32
        and indices.ndim == 2
        and indices.shape[1] == 8
        and weights.shape == indices.shape
        and weights.dtype == torch.float32
        and call["filter_expert"]
        and list(call["block_shape"] or ()) == [128, 128]
        and call["use_fp8_w8a8"]
        and not call["per_channel_quant"]
        and call["bias"] is None
        and call["B_zp"] is None
        and call["B_scale"] is not None
        and call["add_output_mask"] is None
        and not any(
            call[key]
            for key in (
                "a_use_tma",
                "b_use_tma",
                "c_sorted",
                "mask_output",
                "fuse_sum_all_reduce",
                "fuse_add_to_output",
                "fuse_swiglu",
                "lora_preserve_base",
            )
        )
        and call["a_output_slices"] == 1
        and config["BLOCK_SIZE_M"] == 16
        and 0 < call["expert_ids"].numel() <= 512
        and a.device.type == "musa"
        and c.dtype == torch.bfloat16
        and b.shape == (36, 4096, 2048 if down else 4096)
        and b.dtype == fp8
        and a.ndim == 2
        and a.shape[1] == k
        and a.dtype in (fp8, torch.bfloat16)
        and a.shape[0] >= (local_routes if down else indices.shape[0])
        and (a.dtype != fp8 or call["A_scale"] is not None)
        and c.numel() == local_routes * n
        and all(x.is_contiguous() for x in (a, b, c, indices, weights, call["B_scale"]))
    )


def _run_projection(kernels, arguments, original, *args, **kwargs):
    scope = _sequence.get()
    if scope is None:
        return original(*args, **kwargs)

    bound = arguments.bind(*args, **kwargs)
    bound.apply_defaults()
    call = bound.arguments
    gate = call["top_k"] == 8 and not call["mul_routed_weight"]
    down = call["top_k"] == 1 and call["mul_routed_weight"]
    if not (gate or down) or not _compatible(call, scope, down):
        return original(*args, **kwargs)

    from sglang_fl.dispatch import resolve_op

    try:
        compact = resolve_op("compact_fp8_verify_moe_routing")
        project = resolve_op("fp8_verify_moe_projection")
    except RuntimeError:
        return original(*args, **kwargs)

    import torch

    activation, scales = call["A"], call["A_scale"]
    if activation.dtype != torch.float8_e4m3fn:
        quantize = (
            kernels.sglang_per_token_group_quant_fp8
            if kernels._is_cuda
            else kernels.per_token_group_quant_fp8
        )
        activation, scales = quantize(activation, 128)
    raw = call["sorted_token_ids"], call["expert_ids"], call["num_tokens_post_padded"]
    cached = scope["routing"]
    if cached is None or any(
        tensor is not prior for tensor, prior in zip(raw, cached[0])
    ):
        cached = raw, compact(*raw, 16)
        scope["routing"] = cached
    project(
        activation,
        call["B"],
        scales,
        call["B_scale"],
        call["C"],
        call["topk_ids"],
        call["topk_weights"],
        cached[1],
        16,
        multiply_route_weight=down,
    )


def setup_musa_verify_fp8_moe():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from triton.backends.mthreads.compiler import MUSAOptions

    if "tme_issue_warp" not in MUSAOptions.__dataclass_fields__:
        return
    layer = import_module(_sequence_module)
    sequence = signature(layer._fused_moe_kernel_sequence)
    projection = signature(layer.invoke_fused_moe_kernel)
    kernels = import_module("sglang.kernels.ops.moe.fused_moe_triton_kernels")
    HookRegistry.register(_capture_target, _capture_verify, HookType.AROUND)
    HookRegistry.register(
        _sequence_module + "._fused_moe_kernel_sequence",
        partial(_scope_sequence, sequence),
        HookType.AROUND,
    )
    HookRegistry.register(
        _sequence_module + ".invoke_fused_moe_kernel",
        partial(_run_projection, kernels, projection),
        HookType.AROUND,
    )
