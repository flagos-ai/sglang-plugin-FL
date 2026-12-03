# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

from ._function_patch import install_body_patch

_QUALIFIED_ROWS = frozenset((8, 16, 24, 32, 40, 48, 56, 64, 80, 120, 160, 200, 240, 280, 320))


def _project_lm_head(hidden_states, weight):
    import torch

    from sglang.srt.runtime_context import get_disagg

    activations = hidden_states.to(weight.dtype)
    if (
        activations.device.type == "musa"
        and weight.device == activations.device
        and activations.dtype == weight.dtype == torch.bfloat16
        and activations.ndim == 2
        and weight.shape == (19360, 4096)
        and activations.shape[1] == weight.shape[1]
        and activations.shape[0] in _QUALIFIED_ROWS
        and activations.is_contiguous()
        and weight.is_contiguous()
        and get_disagg().disaggregation_mode == "decode"
    ):
        output = activations.new_empty((activations.shape[0], weight.shape[0]))
        return torch.ops.aten.mm.out(activations, weight.T, out=output)
    return torch.matmul(activations, weight.T)


def _route_normal_projection(body, callback):
    candidates = [
        statement
        for statement in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(statement, ast.Assign)
        and ast.unparse(statement) == (
            "logits = torch.matmul(hidden_states.to(lm_head.weight.dtype), lm_head.weight.T)"
        )
    ]
    if len(candidates) != 1:
        return False
    candidates[0].value = ast.parse(
        f"{callback}(hidden_states, lm_head.weight)", mode="eval"
    ).body
    return True


def apply_lm_head_patch() -> None:
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.utils import is_musa

    if is_musa():
        install_body_patch(
            LogitsProcessor._compute_lm_head, _route_normal_projection, _project_lm_head
        )
