# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from inspect import signature

from ._function_patch import install_body_patch


def _mate_output_views(out, sqrsum):
    return (
        out.squeeze(0) if out.ndim == 3 else out,
        sqrsum.squeeze(0) if sqrsum.ndim == 2 else sqrsum,
    )


def _adapt_mate_output_layout(body, callback):
    if not body or not isinstance(body[-1], ast.Expr):
        return False
    call = body[-1].value
    if not (
        isinstance(call, ast.Call)
        and ast.unparse(call.func) == "deep_gemm.tf32_hc_prenorm_gemm"
    ):
        return False
    body.insert(
        -1,
        ast.parse(
            'if x.device.type == "musa" and (num_splits is None or num_splits <= 1):\n'
            f"    out, sqrsum = {callback}(out, sqrsum)"
        ).body[0],
    )
    return True


def apply_hc_prenorm_patch() -> None:
    try:
        from sglang.srt.layers.deep_gemm_wrapper import entrypoint
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "sglang.srt.layers.deep_gemm_wrapper",
            "sglang.srt.layers.deep_gemm_wrapper.entrypoint",
        }:
            raise
        return
    target = getattr(entrypoint, "tf32_hc_prenorm_gemm", None)
    if target is None or tuple(signature(target).parameters) != (
        "x",
        "fn",
        "out",
        "sqrsum",
        "num_splits",
    ):
        return
    install_body_patch(target, _adapt_mate_output_layout, _mate_output_views)
