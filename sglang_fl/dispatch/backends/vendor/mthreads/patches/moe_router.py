# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

from ._function_patch import install_body_patch


def _try_musa_router(
    hidden_states, gating_output, correction_bias, topk, renormalize,
    num_expert_group, topk_group, num_fused_shared_experts,
    routed_scaling_factor, apply_routed_scaling_factor_on_output,
):
    import torch

    from sglang_fl.dispatch import resolve_op

    if (
        gating_output.device.type != "musa"
        or num_expert_group != 1
        or topk_group != 1
        or num_fused_shared_experts != 0
        or topk != 8
        or not renormalize
        or routed_scaling_factor != 2.5
        or apply_routed_scaling_factor_on_output
        or gating_output.ndim != 2
        or gating_output.shape[1] != 288
        or hidden_states.shape[0] != gating_output.shape[0]
        or correction_bias.shape != (288,)
        or gating_output.dtype not in (torch.bfloat16, torch.float32)
        or correction_bias.dtype != torch.float32
        or gating_output.device != correction_bias.device
    ):
        return None
    try:
        route = resolve_op("moe_topk_from_router_logits")
    except RuntimeError:
        if not (gating_output.is_contiguous() and correction_bias.is_contiguous()):
            return None
        try:
            select = resolve_op("moe_topk_from_sigmoid_scores")
        except RuntimeError:
            return None
        return select(gating_output.float().sigmoid(), correction_bias)
    return route(gating_output, correction_bias)


def _route_musa_router(body, callback):
    if (
        not body
        or ast.unparse(body[0]) != "num_tokens = gating_output.shape[0]"
        or not any(
            isinstance(n, ast.Call) and ast.unparse(n.func) == "biased_grouped_topk_impl"
            for n in ast.walk(ast.Module(body=body, type_ignores=[]))
        )
    ):
        return False
    body[:0] = ast.parse(
        f"_fl_topk = {callback}(hidden_states, gating_output, correction_bias, topk, "
        "renormalize, num_expert_group, topk_group, num_fused_shared_experts, "
        "routed_scaling_factor, apply_routed_scaling_factor_on_output)\n"
        "if _fl_topk is not None:\n"
        "    return _fl_topk"
    ).body
    return True


def setup_moe_router() -> None:
    from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu
    from sglang.srt.utils import is_musa

    if is_musa():
        install_body_patch(biased_grouped_topk_gpu, _route_musa_router, _try_musa_router)
