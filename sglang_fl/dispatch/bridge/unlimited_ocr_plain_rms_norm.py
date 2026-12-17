"""Dispatch the OCR standalone RMSNorm to the existing FlagGems provider."""

import torch

from .rms_norm import rms_norm_bridge


def ordinary_rms_norm(original, layer, x, residual=None, post_residual_addition=None):
    if residual is None and post_residual_addition is None:
        from sglang.srt.layers.layernorm import RMSNorm, is_batch_invariant_mode_enabled

        weight = layer.weight
        if (type(layer) is RMSNorm and layer.variance_size_override is None
                and layer.override_orig_dtype is None and not layer.cast_x_before_out_mul
                and not layer.fp32_residual and not getattr(layer, "x_pad_to_multiple", 0)
                and not is_batch_invariant_mode_enabled()
                and x.device.type == "musa" and x.dtype == torch.bfloat16
                and x.ndim == 2 and x.shape[0] > 0 and x.shape[1] == 1280
                and x.is_contiguous() and weight.dtype == x.dtype and weight.device == x.device
                and weight.shape == (1280,) and weight.is_contiguous()
                and layer.variance_epsilon > 0):
            return rms_norm_bridge(layer, x)
    return original(layer, x, residual, post_residual_addition)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register("sglang.srt.layers.layernorm.RMSNorm.forward_cuda",
                          ordinary_rms_norm, HookType.AROUND)
