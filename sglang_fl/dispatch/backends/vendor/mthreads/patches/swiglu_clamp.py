# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from inspect import signature

from ._function_patch import install_body_patch


def _musa_route(body, callback):
    if len(body) != 1 or not isinstance(body[0], ast.If):
        return False
    if not isinstance(body[0].test, ast.Name) or body[0].test.id != "_is_xpu":
        return False
    body.insert(
        0,
        ast.parse(
            f'if input.device.type == "musa":\n'
            f"    return {callback}(input, output, swiglu_limit)"
        ).body[0],
    )
    return True


def apply_swiglu_clamp_patch() -> None:
    try:
        from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "sglang.kernels",
            "sglang.kernels.ops",
            "sglang.kernels.ops.activation",
            "sglang.kernels.ops.activation.silu_and_mul_clamp",
        }:
            raise
        return
    from sglang_fl.dispatch import resolve_op

    if tuple(signature(silu_and_mul_clamp).parameters) != (
        "input",
        "output",
        "swiglu_limit",
    ):
        return
    if "_sglang_fl_musa_silu_and_mul_clamp" in silu_and_mul_clamp.__code__.co_names:
        return

    def dispatch(input, output, swiglu_limit):
        return resolve_op("silu_and_mul_clamp")(input, output, swiglu_limit)

    install_body_patch(silu_and_mul_clamp, _musa_route, dispatch)
