# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""S5000 launch geometry for the stock KDA verifier."""

from functools import wraps
from inspect import signature


def _verify_launch(native, n, h, hv, k, v, is_kda, target_verify):
    if (
        not is_kda
        or not target_verify
        or n <= 0
        or native != (32, 1)
        or (k, v) != (128, 128)
        or h != hv
    ):
        return native
    if h == 8:
        return 8, 1
    if h == 64 and 2 <= n <= 8:
        return (16 if n <= 3 else 8), 1
    return native


def setup_kda_verify_launch() -> None:
    import torch

    if not torch.musa.is_available() or "S5000" not in torch.musa.get_device_name(
        torch.musa.current_device()
    ):
        return

    from sglang.kernels.ops.attention.linear import fused_sigmoid_gating_recurrent

    module = fused_sigmoid_gating_recurrent
    original = getattr(module, "_select_recurrent_launch_config", None)
    if original is None or getattr(original, "_fl_musa_kda_verify", False):
        return
    try:
        signature(original).bind(
            1, 8, 8, 128, 128, True, target_verify=True, cache_steps=4
        )
    except TypeError:
        return

    @wraps(original)
    def select(n, h, hv, k, v, is_kda, target_verify=False, *, cache_steps=0):
        native = original(
            n, h, hv, k, v, is_kda, target_verify=target_verify, cache_steps=cache_steps
        )
        return _verify_launch(native, n, h, hv, k, v, is_kda, target_verify)

    select._fl_musa_kda_verify = True
    module._select_recurrent_launch_config = select
