# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

from ._function_patch import install_body_patch


def _use_scalar_fill(body, callback):
    calls = {}
    for statement in body:
        if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
            continue
        call = statement.value
        if not isinstance(call.func, ast.Attribute) or call.func.attr != "copy_":
            continue
        scale = ast.unparse(call.func.value)
        if scale in {"layer.k_scale", "layer.v_scale"} and len(call.args) == 1:
            if ast.unparse(call.args[0]) == scale.removeprefix("layer.") and not call.keywords:
                calls[scale] = call
    if set(calls) != {"layer.k_scale", "layer.v_scale"}:
        return False
    for call in calls.values():
        call.func.attr = "fill_"
    return True


def apply_fp8_cache_scale_patch() -> None:
    from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
    from sglang.srt.utils import is_musa

    if is_musa():
        install_body_patch(
            BaseKVCacheMethod.process_weights_after_loading, _use_scalar_fill, None
        )
