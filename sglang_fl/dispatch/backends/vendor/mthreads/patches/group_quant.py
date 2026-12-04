# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from contextvars import ContextVar

from ._function_patch import install_body_patch

_active_graph = ContextVar("sglang_fl_musa_group_quant_graph", default=None)


def _scope_graph_capture(original, backend, *args, **kwargs):
    import torch

    if torch.device(backend._cuda_graph_runner.device).type != "musa":
        return original(backend, *args, **kwargs)
    warmed = getattr(backend, "_fl_group_quant_warmed", None)
    if warmed is None:
        warmed = backend._fl_group_quant_warmed = set()
    token = _active_graph.set(warmed)
    try:
        return original(backend, *args, **kwargs)
    finally:
        _active_graph.reset(token)


def _try_group_quant(
    value, group_size, eps, column_major_scales, scale_tma_aligned,
    scale_ue8m0, fuse_silu_and_mul, masked_m, output_q, output_s,
):
    warmed = _active_graph.get()
    if warmed is None:
        return None

    import torch

    from sglang_fl.dispatch import resolve_op

    if (
        value.device.type != "musa"
        or value.dtype != torch.bfloat16
        or value.ndim != 2
        or group_size != 128
        or eps != 1.0e-10
        or column_major_scales
        or scale_tma_aligned
        or scale_ue8m0
        or fuse_silu_and_mul
        or masked_m is not None
        or not 0 < value.numel() < 2**31
    ):
        return None

    rows, width = value.shape
    for output, shape, dtype in (
        (output_q, value.shape, torch.float8_e4m3fn),
        (output_s, (rows, width // 128), torch.float32),
    ):
        if output is not None and (
            output.shape != shape
            or output.dtype != dtype
            or output.device != value.device
            or not output.is_contiguous()
        ):
            return None

    spans = sorted(
        (tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size())
        for tensor in (value, output_q, output_s)
        if tensor is not None
    )
    if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
        return None

    block_groups = 64 if value.numel() // 128 >= 262144 else 32
    key = (
        value.device, block_groups,
        tuple(tensor.data_ptr() % 16 if tensor is not None else 0
              for tensor in (value, output_q, output_s)),
    )
    capturing = torch.musa.is_current_stream_capturing()
    if capturing and key not in warmed:
        return None
    try:
        quantize = resolve_op("per_token_group_quant_fp8_row_major")
    except RuntimeError:
        return None
    result = quantize(
        value, output_q=output_q, output_s=output_s, block_groups=block_groups
    )
    if not capturing:
        warmed.add(key)
    return result


def _route_group_quant(body, callback):
    anchors = [
        index
        for index, node in enumerate(body)
        if isinstance(node, ast.Assert) and ast.unparse(node.test) == "x.is_contiguous()"
    ]
    if len(anchors) != 1:
        return False
    index = anchors[0] + 1
    body[index:index] = ast.parse(
        f"_fl_quantized = {callback}(x, group_size, eps, column_major_scales, "
        "scale_tma_aligned, scale_ue8m0, fuse_silu_and_mul, masked_m, output_q, output_s)\n"
        "if _fl_quantized is not None:\n"
        "    return _fl_quantized"
    ).body
    return True


def setup_group_quant() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8

    if not install_body_patch(
        sglang_per_token_group_quant_fp8, _route_group_quant, _try_group_quant
    ):
        return
    base = "sglang.srt.model_executor.runner_backend."
    for module, cls in (
        ("breakable_cuda_graph_backend", "BreakableCudaGraphBackend"),
        ("full_cuda_graph_backend", "FullCudaGraphBackend"),
    ):
        HookRegistry.register(
            f"{base}{module}.{cls}.capture_one", _scope_graph_capture, HookType.AROUND
        )
