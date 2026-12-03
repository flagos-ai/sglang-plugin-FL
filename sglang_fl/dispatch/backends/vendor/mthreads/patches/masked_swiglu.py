# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from importlib import import_module
from inspect import signature

from ._function_patch import install_body_patch


def _admit_musa_clamp(body, callback):
    branches = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "swiglu_limit is not None"
    ]
    if len(branches) != 1:
        return False
    scoped = ast.Module(body=branches[0].body, type_ignores=[])
    guards = [
        node
        for node in ast.walk(scoped)
        if isinstance(node, ast.Assert)
        and ast.unparse(node.test) in {"_is_cuda or _is_hip or _is_xpu", "_is_cuda or _is_xpu"}
    ]
    if len(guards) != 2:
        return False
    for guard in guards:
        guard.test = ast.parse(
            f"{ast.unparse(guard.test)} or {callback}()", mode="eval"
        ).body
    return True


def _varlen_swiglu(
    original,
    gateup_output,
    masked_m,
    group_size,
    topk,
    swiglu_limit=None,
    swizzle=False,
    gemm1_alpha=None,
    gemm1_clamp_limit=None,
    num_real_tokens=None,
    silu_mul_keep_fp32=False,
):
    from sglang.srt.layers import deep_gemm_wrapper

    from sglang_fl.dispatch import resolve_op

    if (
        gateup_output.device.type == "musa"
        and masked_m is not None
        and group_size == 128
        and not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        and not swizzle
        and gemm1_alpha is None
        and (swiglu_limit is not None or silu_mul_keep_fp32)
    ):
        return resolve_op("masked_swiglu_fp8")(
            gateup_output,
            masked_m,
            swiglu_limit=swiglu_limit,
            keep_fp32=silu_mul_keep_fp32,
        )
    return original(
        gateup_output,
        masked_m,
        group_size,
        topk,
        swiglu_limit=swiglu_limit,
        swizzle=swizzle,
        gemm1_alpha=gemm1_alpha,
        gemm1_clamp_limit=gemm1_clamp_limit,
        num_real_tokens=num_real_tokens,
        silu_mul_keep_fp32=silu_mul_keep_fp32,
    )


def setup_masked_swiglu() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    try:
        from sglang.srt.layers.moe.moe_runner import deep_gemm

        fused_moe = import_module(
            "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe"
        )
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "sglang.srt.layers.moe.moe_runner.deep_gemm",
            "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe",
        }:
            raise
        return
    prefill = getattr(fused_moe, "_fused_moe_kernel_sequence", None)
    if prefill is not None:
        install_body_patch(prefill, _admit_musa_clamp, is_musa)
    target = getattr(deep_gemm, "_varlen_deep_gemm_silu_mul_quant", None)
    if target is None or tuple(signature(target).parameters) != tuple(
        signature(_varlen_swiglu).parameters
    )[1:]:
        return
    HookRegistry.register(
        "sglang.srt.layers.moe.moe_runner.deep_gemm._varlen_deep_gemm_silu_mul_quant",
        _varlen_swiglu,
        HookType.AROUND,
    )
