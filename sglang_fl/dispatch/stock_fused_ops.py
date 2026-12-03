# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

from .bridge import gemma_rms_norm_bridge, rms_norm_bridge, silu_and_mul_bridge

def _rms_norm(self, x, residual=None, post_residual_addition=None, quant_linear=None):
    if (
        post_residual_addition is not None
        or quant_linear is not None
        or self._quant_linear is not None
        or self.variance_size_override is not None
        or self.cast_x_before_out_mul
        or self.fp32_residual
        or self.override_orig_dtype is not None
        or not self.has_weight
        or is_batch_invariant_mode_enabled()
    ):
        return self.forward_native(x, residual, post_residual_addition, quant_linear)
    return rms_norm_bridge(self, x, residual)


def _gemma_rms_norm(self, x, residual=None, post_residual_addition=None):
    if post_residual_addition is not None:
        return self.forward_native(x, residual, post_residual_addition)
    return gemma_rms_norm_bridge(self, x, residual)


def get_stock_fused_forwards():
    """Return the stock MUSA forwards qualified with GLM-5.3 Flash."""
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm

    return {
        SiluAndMul: silu_and_mul_bridge,
        RMSNorm: _rms_norm,
        GemmaRMSNorm: _gemma_rms_norm,
    }
