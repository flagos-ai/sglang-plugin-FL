"""Route GCU400 compute_position to the torch fallback; keep upstream triton on GCU300."""

from __future__ import annotations

import torch

_ARCH_MAJOR_CACHE: dict = {}


def _needs_torch_fallback(device) -> bool:
    if device.type != "gcu":
        return False
    index = device.index if device.index is not None else torch.gcu.current_device()
    if index not in _ARCH_MAJOR_CACHE:
        _ARCH_MAJOR_CACHE[index] = torch.gcu.get_device_properties(index).major
    return _ARCH_MAJOR_CACHE[index] >= 4


def compute_position_gcu(
    original,
    attn_backend,
    extend_prefix_lens,
    extend_seq_lens,
    extend_seq_lens_sum,
):
    if _needs_torch_fallback(extend_seq_lens.device):
        from sglang.srt.model_executor.forward_batch_info import compute_position_torch

        return compute_position_torch(extend_prefix_lens, extend_seq_lens)
    return original(attn_backend, extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum)


def patch_compute_position():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.model_executor.forward_batch_info.compute_position",
        compute_position_gcu,
        HookType.AROUND,
    )
