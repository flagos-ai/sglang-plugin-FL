# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# FlagOS GemmaRMSNorm implementation using FlagGems-sglang kernels.
# GemmaRMSNorm: output = rms_norm(x) * (weight + 1.0)

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def is_gemma_rms_norm_available() -> bool:
    """Dispatch selects one backend for both residual and non-residual calls."""
    try:
        import flaggems_sglang

        norm = flaggems_sglang.get_op("gemma_rmsnorm")
        fused_add_norm = flaggems_sglang.get_op("gemma_fused_add_rmsnorm")
    except ModuleNotFoundError as e:
        if e.name != "flaggems_sglang":
            logger.warning("Failed to import flaggems_sglang: %s", e)
        return False
    except Exception as e:
        logger.warning("Failed to load GemmaRMSNorm from flaggems_sglang: %s", e)
        return False
    return callable(norm) and callable(fused_add_norm)


def gemma_rms_norm_flagos(
    obj,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Gemma-style RMS normalization using FlagGems-sglang.

    Args:
        obj: The calling obj (provides obj.weight, obj.variance_epsilon)
        x: Input tensor
        residual: Optional residual tensor

    Returns:
        Normalized tensor, or tuple of (normalized, x + residual) if residual
        provided
    """
    if x.numel() == 0:
        return x if residual is None else (x, residual)

    import flaggems_sglang

    op_name = "gemma_rmsnorm" if residual is None else "gemma_fused_add_rmsnorm"
    kernel = flaggems_sglang.get_op(op_name)
    if not callable(kernel):
        raise RuntimeError(f"flaggems_sglang does not provide {op_name}")

    # Vendor kernels address rows as a dense [M, D] matrix.
    shape = x.shape
    x2d = x.reshape(-1, shape[-1]).contiguous()
    eps = obj.variance_epsilon

    if residual is None:
        out = kernel(x2d, obj.weight, eps)
        return out.view(shape)

    # The fused kernel normalizes the FP32 sum before casting it back to
    # the input dtype. The returned residual contains the rounded sum.
    out, residual_out = kernel(
        x2d,
        residual.reshape(-1, shape[-1]).contiguous(),
        obj.weight,
        eps,
    )
    return out.view(shape), residual_out.view(residual.shape)
