# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from inspect import signature

from ._function_patch import install_body_patches

_snapshot_available = False
_SCATTERS = (
    "fused_mamba_state_scatter_with_mask",
    "fused_conv_window_scatter_with_mask",
)


def _is_musa(tensor):
    return tensor.device.type == "musa"


def _allow_musa_device(body, callback):
    # The shared device check also covers caller-owned source and destination
    # below. The native kernels, layout validation, and mutation stay intact.
    block = ast.Module(body=body, type_ignores=[])
    expected = ast.dump(ast.parse("dst.is_cuda or dst.is_xpu", mode="eval").body)
    matches = [
        node
        for node in ast.walk(block)
        if isinstance(node, ast.BoolOp) and ast.dump(node) == expected
    ]
    if len(matches) != 1:
        return False
    matches[0].values.append(ast.parse(f"{callback}(dst)", mode="eval").body)
    return True


def _use_device_only_conv_scatter(body, callback):
    # The batched path builds its first pointer table with a synchronous H2D.
    # Use the existing per-buffer fused scatter, which needs no pointer table.
    guard = ast.parse(f"if pairs and {callback}(pairs[0][0]):\n    return False")
    body[:0] = guard.body
    return True


def apply_mamba_snapshot_patches() -> None:
    global _snapshot_available
    if _snapshot_available:
        return
    try:
        from sglang.kernels.ops.mamba import mamba_state_scatter_triton
    except ImportError:
        return
    targets = [getattr(mamba_state_scatter_triton, name, None) for name in _SCATTERS]
    params = ("dst", "src", "dst_indices_raw", "step_indices_raw", "src_indices_raw")
    if any(fn is None or tuple(signature(fn).parameters) != params for fn in targets):
        return
    patches = [(fn, _allow_musa_device, _is_musa) for fn in targets]
    conv_multi_eligible = getattr(mamba_state_scatter_triton, "_conv_multi_eligible", None)
    if conv_multi_eligible is not None and tuple(
        signature(conv_multi_eligible).parameters
    ) == ("pairs",):
        patches.append((conv_multi_eligible, _use_device_only_conv_scatter, _is_musa))
    _snapshot_available = install_body_patches(patches)


def mamba_snapshots_available() -> bool:
    return _snapshot_available
