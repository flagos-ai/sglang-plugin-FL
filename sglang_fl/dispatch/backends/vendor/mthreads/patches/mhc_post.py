# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast

from ._function_patch import install_body_patch
from .prefill_graph import prefill_capture_runner


def _try_mhc_post(x, residual, post, comb):
    runner = prefill_capture_runner.get()
    if runner is None:
        return None

    import torch

    from sglang_fl.dispatch import resolve_op

    rows = x.shape[0]
    if (
        x.device.type != "musa"
        or x.dtype != torch.bfloat16
        or x.shape != (rows, 4096)
        or residual.shape != (rows, 4, 4096)
        or residual.dtype != x.dtype
        or post.shape != (rows, 4, 1)
        or comb.shape != (rows, 4, 4)
        or post.dtype != torch.float32
        or comb.dtype != torch.float32
        or not (0 < rows < (2**31 // (4 * 4096)))
        or not x.is_contiguous()
        or any(t.device != x.device or not t.is_contiguous() for t in (residual, post, comb))
    ):
        return None

    warmed = getattr(runner, "_fl_mhc_post_warmed", None)
    if warmed is None:
        warmed = runner._fl_mhc_post_warmed = set()
    capturing = torch.musa.is_current_stream_capturing()
    if capturing and rows not in warmed:
        return None
    try:
        mhc_post = resolve_op("mhc_post_four_streams")
    except RuntimeError:
        return None
    result = mhc_post(x, residual, post, comb)
    if not capturing:
        warmed.add(rows)
    return result


def _route_mhc_post(body, callback):
    if (
        len(body) != 2
        or not isinstance(body[0], ast.Assign)
        or ast.unparse(body[-1]) != "return out.type_as(x)"
    ):
        return False
    body[:0] = ast.parse(
        f"_fl_post = {callback}(x, residual, post_layer_mix, comb_res_mix)\n"
        "if _fl_post is not None:\n"
        "    return _fl_post"
    ).body
    return True


def setup_mhc_post() -> None:
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    from sglang.kernels.ops.layernorm import mhc
    original = getattr(mhc, "_mhc_post_torch", None)
    install_body_patch(original, _route_mhc_post, _try_mhc_post)
