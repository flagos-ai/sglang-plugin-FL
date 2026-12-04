# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

from ._function_patch import install_body_patch
from .prefill_graph import prefill_capture_runner


def _try_prefill_moe(
    activation, weight, output, scale, weight_scale, expert_ids, routing_weights,
    top_k, mul_routed_weight,
):
    runner = prefill_capture_runner.get()
    if runner is None:
        return False

    import torch

    from sglang_fl.dispatch import resolve_op

    rows = expert_ids.shape[0]
    if (
        activation.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or (activation.dtype == torch.bfloat16 and not mul_routed_weight)
        or output.dtype != torch.bfloat16
        or output.device != activation.device
        or not output.is_contiguous()
        or output.numel() != rows * 8 * 4096
        or output.untyped_storage().data_ptr() == activation.untyped_storage().data_ptr()
    ):
        return False
    try:
        prepare = resolve_op("fp8_prefill_moe_plan")
        run = resolve_op("run_fp8_prefill_moe_plan")
    except RuntimeError:
        return False
    plans = getattr(runner, "_fl_fp8_moe_plans", None)
    if plans is None:
        plans = runner._fl_fp8_moe_plans = {}
        runner._fl_fp8_moe_workspaces = {}
    workspace_key = (activation.device, rows)
    key = (
        workspace_key, top_k, mul_routed_weight, activation.dtype,
        weight.data_ptr(), weight_scale.data_ptr(),
        scale.stride() if scale is not None else None,
    )
    plan = plans.get(key)
    if plan is None:
        if torch.musa.is_current_stream_capturing():
            return False
        prepared = prepare(
            activation, weight, scale, weight_scale, expert_ids, routing_weights,
            top_k=top_k, mul_routed_weight=mul_routed_weight,
            workspace=runner._fl_fp8_moe_workspaces.get(workspace_key),
        )
        if prepared is None:
            return False
        plan, workspace = prepared
        plans[key] = plan
        runner._fl_fp8_moe_workspaces[workspace_key] = workspace
    run(
        plan, activation, scale, expert_ids, routing_weights, output
    )
    return True


def _route_prefill_moe(body, callback):
    pre_quant = [
        index for index, node in enumerate(body)
        if isinstance(node, ast.Assign) and ast.unparse(node) == "padded_size = 0"
    ]
    post_quant = [
        index for index, node in enumerate(body)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Lambda)
        and ast.unparse(node.targets[0]) == "grid"
    ]
    if len(pre_quant) != 1 or len(post_quant) != 1 or pre_quant[0] >= post_quant[0]:
        return False
    candidates = (
        (post_quant[0], "A.dtype == torch.float8_e4m3fn"),
        (pre_quant[0], "A.dtype == torch.bfloat16 and mul_routed_weight"),
    )
    for index, dtype_check in candidates:
        source = f"""
if (
    A.device.type == "musa" and {dtype_check}
    and use_fp8_w8a8 and compute_type == tl.bfloat16
    and block_shape == [128, 128] and a_output_slices == 1
    and bias is None and B_zp is None and B_scale is not None
    and add_output_mask is None
    and not (
        use_int8_w8a8 or use_int8_w8a16 or use_int4_w4a16 or per_channel_quant
        or no_combine or c_sorted or fuse_sum_all_reduce or fuse_add_to_output
        or mask_output or lora_preserve_base or fuse_swiglu
    )
):
    if {callback}(A, B, C, A_scale, B_scale, topk_ids, topk_weights,
                  top_k, mul_routed_weight):
        return
"""
        body[index:index] = ast.parse(source).body
    return True


def setup_fp8_prefill_moe() -> None:
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel

    install_body_patch(invoke_fused_moe_kernel, _route_prefill_moe, _try_prefill_moe)
